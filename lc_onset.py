"""Lane-change coverage by onset time: does DeMo miss lane changes that have not started yet?

For every true lane change (label LANE_CHANGE_L / _R) we measure, from the ground-truth track
and the lane graph, the signed sideways offset from the start lane (and the lanes reachable by
driving on) at every step, history included. Then

  onset    = first future step from which the offset toward the target side stays >= ONSET_M
             until the car crosses into the new lane ("already started" if it holds at t = 0,
             or the car already moves sideways toward the target at >= LAT_V m/s at t = 0)
  crossing = first future step with offset >= CROSS_M (the car's centre is over the line)

and report Cov@6 (any of the 6 paths labelled with the true lane change) per onset bucket, for
each npz from `fusion_intent.py extract` (plain DeMo, slots v1, v2, ...).

Usage
  python lc_onset.py --raw_root /content/av2_val5k --split val \
      --labels data/intention_labels_val5k/val.csv \
      --npz DeMo=/content/drive/MyDrive/thesis_demo/fusion_val.npz \
            v1=/content/drive/MyDrive/thesis_demo/sem_v1_val.npz
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing
from pathlib import Path

import numpy as np

from intention_labels import (CLASSES, HIST_STEPS, lane_candidates, offset_from_lanes, reachable)

LC_L, LC_R = CLASSES.index("LANE_CHANGE_L"), CLASSES.index("LANE_CHANGE_R")
ONSET_M = 0.5    # sideways offset that counts as "the lane change has started"
CROSS_M = 1.75   # about half a lane: the car's centre is over the line
LAT_V = 0.3      # m/s sideways toward the target at t = 0 = already started
BUCKETS = [("already started", -1e9, 0.0), ("within 0-1 s", 0.0, 1.0), ("within 1-2 s", 1.0, 2.0),
           ("within 2-3 s", 2.0, 3.0), ("within 3-4 s", 3.0, 4.0), ("within 4-6 s", 4.0, 6.01)]

CROSS_BUCKETS = [("crosses in 0-1 s", -1e9, 1.0), ("crosses in 1-2 s", 1.0, 2.0), ("crosses in 2-3 s", 2.0, 3.0),
                 ("crosses in 3-4 s", 3.0, 4.0), ("crosses in 4-6 s", 4.0, 6.01)]


def onset_of(job):
    from av2.datasets.motion_forecasting import scenario_serialization
    from av2.map.map_api import ArgoverseStaticMap
    sid, raw_root, split, lab = job
    d = Path(raw_root) / split / sid
    sc = scenario_serialization.load_argoverse_scenario_parquet(d / f"scenario_{sid}.parquet")
    am = ArgoverseStaticMap.from_json(d / f"log_map_archive_{sid}.json")
    tr = next(t for t in sc.tracks if t.track_id == sc.focal_track_id)
    st = {s.timestep: s for s in tr.object_states}
    now = HIST_STEPS - 1
    if now not in st:
        return sid, lab, None, None, None
    p0, h0 = np.array(st[now].position), st[now].heading
    c0 = lane_candidates(am, p0, h0)
    if not c0:
        return sid, lab, None, None, None
    l0 = c0[0]                                   # same start lanes as the label rules
    nb = {am.get_lane_segment_left_neighbor_id(l0), am.get_lane_segment_right_neighbor_id(l0)}
    c0 = [l0] + [c for c in c0[1:] if c not in nb]
    lanes = set().union(*(reachable(am, s) for s in c0))
    sign = 1.0 if lab == LC_L else -1.0
    steps = [t for t in range(now - 10, now + 61) if t in st]
    off = {}
    for t in steps:
        o, side = offset_from_lanes(am, np.array(st[t].position), lanes)
        off[t] = o * (1.0 if side > 0 else -1.0) * sign     # > 0 = toward the target lane
    fut = [t for t in steps if t > now]
    cross = next((t for t in fut if off[t] >= CROSS_M), None)
    if cross is None:
        return sid, lab, None, None, off.get(now)
    # walk back from the crossing while the offset stays above ONSET_M
    t = cross
    while t - 1 in off and off[t - 1] >= ONSET_M and t - 1 >= now:
        t -= 1
    onset = (t - now) / 10.0
    lat_v = (off[now] - off[now - 10]) / 1.0 if now - 10 in off else 0.0
    if off.get(now, 0.0) >= ONSET_M or lat_v >= LAT_V:
        onset = 0.0                               # already over ONSET_M, or moving sideways
    return sid, lab, onset, (cross - now) / 10.0, off.get(now)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--labels", required=True, help="intention label CSV (scenario_id, label)")
    ap.add_argument("--npz", nargs="*", default=[], help="NAME=path from fusion_intent.py extract")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="CSV with one row per lane change")
    a = ap.parse_args()

    jobs = []
    with open(a.labels) as f:
        for r in csv.DictReader(f):
            lab = int(r["label"])
            if lab in (LC_L, LC_R):
                jobs.append((r["scenario_id"], a.raw_root, a.split, lab))
    from tqdm.auto import tqdm
    with multiprocessing.Pool(a.workers) as pool:
        rows = list(tqdm(pool.imap(onset_of, jobs, chunksize=4), total=len(jobs), desc="onset"))

    runs, cond = {}, {}
    for spec in a.npz:
        name, path = spec.split("=", 1)
        if not Path(path).exists():
            print(f"skip {name}: {path} not found")
            continue
        z = np.load(path, allow_pickle=True)
        runs[name] = {s: bool((z["rule"][i] == z["label"][i]).any()) for i, s in enumerate(z["scenario_id"])}
        ok = z["rule"] == z["label"][:, None]
        cond[name] = {s: (float(z["fde"][i][ok[i]].min()), float(z["ade"][i][ok[i]].min()))
                      for i, s in enumerate(z["scenario_id"]) if ok[i].any()}

    def bucket(o):
        if o is None:
            return "no crossing found"
        if o <= 0.0:
            return "already started"
        return next(b for b, lo, hi in BUCKETS if lo < o <= hi)

    names = list(runs)
    order = [b for b, _, _ in BUCKETS] + ["no crossing found"]
    print(f"\n{len(rows)} true lane changes; onset = offset toward the new lane stays >= {ONSET_M} m "
          f"until the crossing (>= {CROSS_M} m)")
    for side, lab in (("both", None), ("left", LC_L), ("right", LC_R)):
        print(f"\nLane changes: {side}")
        print(f"{'onset':20s} {'n':>5s}  {'crossing s':>10s}  " + "  ".join(f"{n + ' Cov@6':>14s}" for n in names))
        for b in order:
            sel = [r for r in rows if bucket(r[2]) == b and (lab is None or r[1] == lab)]
            if not sel:
                continue
            cr = [r[3] for r in sel if r[3] is not None]
            cells = []
            for n in names:
                hit = [runs[n][r[0]] for r in sel if r[0] in runs[n]]
                cells.append(f"{100 * np.mean(hit):13.1f}%" if hit else f"{'-':>14s}")
            print(f"{b:20s} {len(sel):5d}  {np.median(cr) if cr else float('nan'):10.1f}  " + "  ".join(cells))
    # second view, less dependent on thresholds: when does the car cross the line?
    def cbucket(c):
        if c is None:
            return "no crossing found"
        return next(b for b, lo, hi in CROSS_BUCKETS if lo < c <= hi)
    print("\nBy crossing time (the car's centre over the line), both sides")
    print(f"{'crossing':20s} {'n':>5s}  {'':>10s}  " + "  ".join(f"{n + ' Cov@6':>14s}" for n in names))
    for b in [b for b, _, _ in CROSS_BUCKETS] + ["no crossing found"]:
        sel = [r for r in rows if cbucket(r[3]) == b]
        if not sel:
            continue
        cells = []
        for n in names:
            hit = [runs[n][r[0]] for r in sel if r[0] in runs[n]]
            cells.append(f"{100 * np.mean(hit):13.1f}%" if hit else f"{'-':>14s}")
        print(f"{b:20s} {len(sel):5d}  {'':>10s}  " + "  ".join(cells))
    # semantic coverage is not enough: how good is the best lane-change path when there is one?
    print("\nBest right-maneuver path when one exists: condFDE / condADE (m), both sides")
    print(f"{'onset':20s} " + "  ".join(f"{n:>18s}" for n in names))
    for b in order:
        sel = [r for r in rows if bucket(r[2]) == b]
        cells = []
        for n in names:
            v = [cond[n][r[0]] for r in sel if r[0] in cond[n]]
            cells.append(f"{np.mean([x[0] for x in v]):6.2f} / {np.mean([x[1] for x in v]):4.2f} (n{len(v):3d})"
                         if v else f"{'-':>18s}")
        if sel:
            print(f"{b:20s} " + "  ".join(cells))
    print("\n  crossing s = median time until the car's centre is over the line")
    print("  no crossing found = labelled lane change but the offset never reaches "
          f"{CROSS_M} m against these lanes (graph gaps, short moves)")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scenario_id", "label", "onset_s", "crossing_s", "offset_t0_m"] + [f"cov_{n}" for n in names])
            for r in rows:
                w.writerow([r[0], CLASSES[r[1]], r[2], r[3], None if r[4] is None else round(r[4], 2)]
                           + [int(runs[n].get(r[0], -1)) for n in names])
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
