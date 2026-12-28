"""Download the first n AV2 motion-forecasting scenarios of a split (skips files already there).
Usage: python tools/download_av2.py ROOT SPLIT N"""
import concurrent.futures, pathlib, re, socket, sys, time, urllib.parse, urllib.request

socket.setdefaulttimeout(30)
BASE = 'https://argoverse.s3.us-east-1.amazonaws.com'


def keys(split, n):
    out, token = [], None
    while len(out) < 2 * n:
        url = f'{BASE}/?list-type=2&prefix=datasets/av2/motion-forecasting/{split}/&max-keys=1000'
        if token:
            url += '&continuation-token=' + urllib.parse.quote(token)
        xml = urllib.request.urlopen(url).read().decode()
        out += re.findall(r'<Key>([^<]+)</Key>', xml)
        m = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', xml)
        if not m:
            break
        token = m.group(1)
    return out[:2 * n]   # parquet + map json per scenario


def main(root, split, n):
    def fetch(k):
        p = pathlib.Path(k)
        out = pathlib.Path(root) / split / p.parent.name / p.name
        if out.exists():
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                tmp = out.with_suffix(out.suffix + '.tmp')
                urllib.request.urlretrieve(f'{BASE}/{k}', tmp)
                tmp.rename(out)
                return
            except Exception:
                time.sleep(2)
    ks = keys(split, n)
    with concurrent.futures.ThreadPoolExecutor(32) as ex:
        for i, _ in enumerate(ex.map(fetch, ks)):
            if i % 10000 == 0:
                print(f'  {i}/{len(ks)} files', flush=True)
    print(len(list(pathlib.Path(root, split).iterdir())), split, 'scenarios in', root, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
