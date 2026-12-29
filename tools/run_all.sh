#!/usr/bin/env bash
# One-shot pipeline for Colab: setup -> data -> labels/slots -> train -> diagnose.
# Every step is skipped when its result already exists, so after a disconnect just run it again.
# Usage (from a Colab cell, Drive mounted):  !bash tools/run_all.sh
# Env overrides: RUN=v1|v2  TAG=name  ORACLE=1 (true end point as anchor, diagnostic)  ANCHOR_W=20  SLOT_LR=10  LIMIT=300 (smoke test)  STOP_AFTER=data|train  EPOCHS=3  NTRAIN=50000
set -eo pipefail
WORK=${WORK:-/content/drive/MyDrive/thesis_demo}
REPO=$WORK/DeMo
LOG=$WORK/run_all.log
NTRAIN=${NTRAIN:-50000}; EPOCHS=${EPOCHS:-3}
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }
cd "$REPO"
git config core.fileMode false
step "code: $(git log -1 --format='%h %s')"

step "1/9 packages + Mamba"
if ! python -c "import mamba_ssm, av2, hydra" 2>/dev/null; then
  pip install -q av2==0.2.1 hydra-core==1.3.2 pytorch-lightning torchmetrics==0.10.2 timm einops rich gdown tensorboard "numpy<2" ninja packaging wheel
  pip uninstall -y -q mamba_ssm causal_conv1d || true
  (cd third_party/mamba && MAMBA_SKIP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE pip install . --no-build-isolation --no-deps --no-cache-dir 2>&1 | tail -5)
fi
python -c "import torch; from mamba_ssm.modules.mamba_simple import Mamba; m=Mamba(d_model=128,bimamba=True).cuda(); print('Mamba OK', tuple(m(torch.randn(2,60,128,device='cuda')).shape))"

step "2/9 checkpoint"
mkdir -p ckpts; [ -f ckpts/DeMo.ckpt ] || gdown -q 1xqj8T5M2cczIZU26poseAQri6VE6v9a0 -O ckpts/DeMo.ckpt
ls -lh ckpts/DeMo.ckpt

step "3/9 restore cached data from Drive"
if [ ! -d /content/data/DeMo_processed/train ] && [ -f "$WORK/data_cache.tar" ]; then
  tar -xf "$WORK/data_cache.tar" -C /content
fi

step "4/9 val 5k: download + preprocess"
if [ "$(ls /content/val5k/data/DeMo_processed/val 2>/dev/null | wc -l)" -lt 4900 ]; then
  python tools/download_av2.py /content/av2_val5k val 5000
  mkdir -p /content/val5k && (cd /content/val5k && python "$REPO/preprocess.py" --data_root /content/av2_val5k -p)
fi
echo "val processed: $(ls /content/val5k/data/DeMo_processed/val | wc -l)"

step "5/9 train ${NTRAIN}: download + preprocess"
if [ "$(ls /content/data/DeMo_processed/train 2>/dev/null | wc -l)" -lt $((NTRAIN * 98 / 100)) ]; then
  python tools/download_av2.py /content/av2_raw train "$NTRAIN"
  (cd /content && python "$REPO/preprocess.py" --data_root /content/av2_raw -p)
fi
echo "train processed: $(ls /content/data/DeMo_processed/train | wc -l)"

step "6/9 labels + slots (+ save cache to Drive)"
need_raw() { [ -d "$1" ] || { echo "raw data $1 missing: delete $WORK/data_cache.tar and run again"; exit 1; }; }
[ -f data/intention_labels/train.csv ] || { need_raw /content/av2_raw; python intention_labels.py --data_root /content/av2_raw --split train --out data/intention_labels/train.csv; }
[ -f data/intention_labels_val5k/val.csv ] || python intention_labels.py --data_root /content/av2_val5k --split val --out data/intention_labels_val5k/val.csv
[ -f data/semantic_slots/train.csv ] || { need_raw /content/av2_raw; python semantic_slots.py --data_root /content/av2_raw --split train --out data/semantic_slots/train.csv; }
[ -f data/semantic_slots/val.csv ] || python semantic_slots.py --data_root /content/av2_val5k --split val --out data/semantic_slots/val.csv
mkdir -p data/intention_labels_sem
cp data/intention_labels/train.csv data/intention_labels_sem/train.csv
cp data/intention_labels_val5k/val.csv data/intention_labels_sem/val.csv
if [ ! -f "$WORK/data_cache.tar" ]; then
  tar -cf "$WORK/data_cache.tar" -C /content data/DeMo_processed/train val5k/data/DeMo_processed/val av2_val5k
  ls -lh "$WORK/data_cache.tar"
fi
rm -rf /content/data/DeMo_processed/val
ln -s /content/val5k/data/DeMo_processed/val /content/data/DeMo_processed/val
[ "$STOP_AFTER" = data ] && { step "stopped after data"; exit 0; }

# which run: v1 = first semantic-slots run (done 2026-12-28); v2 = anchor loss + slot WTA
RUN=${RUN:-v2}
case "$RUN" in
  v1) SLOT_ARGS="semantic_weight=0.1" ;;
  v2) SLOT_ARGS="semantic_weight=0.1 anchor_weight=${ANCHOR_W:-20} slot_wta=true slot_lr_mult=${SLOT_LR:-10}" ;;
  *)  SLOT_ARGS="${SLOT_ARGS:?set SLOT_ARGS for a custom RUN}" ;;
esac
LIMIT=${LIMIT:-}            # e.g. LIMIT=300: smoke test with 300 training batches, 1 epoch
NAME=sem_${RUN}${TAG:+_$TAG}${ORACLE:+_oracle}${LIMIT:+_smoke}   # TAG=w20 etc. keeps runs apart
ORACLE_ARGS=""; EXTRACT_ORACLE=""
[ -n "$ORACLE" ] && { ORACLE_ARGS="oracle_anchor=true"; EXTRACT_ORACLE="--oracle_anchor"; }   # diagnostic
LIMIT_ARGS=""; [ -n "$LIMIT" ] && { LIMIT_ARGS="limit_train_batches=$LIMIT"; EPOCHS=1; }
MARK="$WORK/${NAME}.done"; [ "$NAME" = sem_v1 ] && MARK="$WORK/sem_train.done"

step "7/9 train $NAME (${EPOCHS} epochs) $SLOT_ARGS $LIMIT_ARGS"
if [ ! -f "$MARK" ]; then
  python train.py datamodule=av2 model=model_forecast gpus=1 sync_bn=false \
    batch_size=32 num_workers=8 output="$NAME" \
    datamodule.target.data_root=/content/data/DeMo_processed \
    pretrained_weights=ckpts/DeMo.ckpt num_intentions=0 \
    semantic_slots=true slot_dir=data/semantic_slots \
    intention_dir=data/intention_labels_sem train_scope=decoder \
    "oversample={1:2,2:2,3:3,4:3}" $SLOT_ARGS $ORACLE_ARGS $LIMIT_ARGS \
    epochs="$EPOCHS" warmup_epochs=0 lr=0.00005 save_top_k=2
  touch "$MARK"
fi
[ "$STOP_AFTER" = train ] && { step "stopped after train"; exit 0; }

step "8/9 diagnosis $NAME"
CK=$( (ls -t outputs/"$NAME"/*/checkpoints/last.ckpt 2>/dev/null || true) | head -1)
[ -n "$CK" ] || CK=$( (ls -t outputs/*/*/checkpoints/last.ckpt 2>/dev/null || true) | head -1)
[ -n "$CK" ] || { echo "no last.ckpt found under outputs/"; exit 1; }
echo "checkpoint: $CK"
python fusion_intent.py extract --ckpt "$CK" --split val \
  --data_root /content/val5k/data/DeMo_processed --raw_root /content/av2_val5k \
  --intention_dir data/intention_labels_val5k --slot_dir data/semantic_slots $EXTRACT_ORACLE --out "$WORK/${NAME}_val.npz"
python fusion_intent.py diagnose --val "$WORK/${NAME}_val.npz" | tee "$WORK/${NAME}_diagnosis.txt"
step "9/9 lane-change coverage by onset time"
if [ ! -f "$WORK/demo_val.npz" ]; then
  [ -f "$WORK/fusion_val.npz" ] && cp "$WORK/fusion_val.npz" "$WORK/demo_val.npz" || \
  python fusion_intent.py extract --ckpt ckpts/DeMo.ckpt --data_root /content/val5k/data/DeMo_processed \
    --raw_root /content/av2_val5k --split val --intention_dir data/intention_labels_val5k --out "$WORK/demo_val.npz"
fi
python lc_onset.py --raw_root /content/av2_val5k --split val --labels data/intention_labels_val5k/val.csv \
  --npz DeMo="$WORK/demo_val.npz" v1="$WORK/sem_v1_val.npz" "$NAME=$WORK/${NAME}_val.npz" \
  --out "$WORK/${NAME}_onset.csv" | tee "$WORK/${NAME}_onset.txt"
step "ALL DONE. Send Claude: $WORK/${NAME}_diagnosis.txt (or the output above)"
