"""Download everything needed to fine-tune gambiarra on native PHerc0139 (9.362 um):

  1. the pretrained gambiarra weights from Hugging Face (scrollprize/ink_paris4_3d_4.8um_gambiarra, MIT), sha256-checked;
  2. only the CT chunks the label windows touch, from the public Vesuvius Challenge open-data bucket:
       PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr, level 0 (uint8, 128^3 uncompressed chunks)
     (~1150 chunks, ~2.4 GB) into data/ct/PHerc0139_9.362um.zarr, a sparse local copy readable with zarr.
The training targets ship with this folder (data/targets). Resumable: finished chunks are skipped.

  python download.py                 # weights + CT
  python download.py --workers 32    # faster on a good connection
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
HF_URL = 'https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra/resolve/main/model.safetensors'
HF_SHA256 = 'a3986efb473364251af075bbcfa1a982a21a08106d7a5d48b9e954dfeca1a433'
CT_URL = ('https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/volumes/'
          '20250728140407-9.362um-1.2m-113keV-masked.zarr/0/')
REACH = 32 + 16          # crop half-size + the train-time crop jitter


def get(url, tries=6):
    for t in range(tries):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if t == tries - 1:
                raise
            print(f'  retry {url[-40:]}: {e}', flush=True)
            time.sleep(2 ** t)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def download_weights(out):
    p = out / 'model.safetensors'
    if p.exists() and sha256(p) == HF_SHA256:
        print(f'weights ok: {p}')
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f'downloading weights -> {p}', flush=True)
    with requests.get(HF_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(p.with_suffix('.part'), 'wb') as f:
            for blk in r.iter_content(1 << 22):
                f.write(blk)
    p.with_suffix('.part').rename(p)
    got = sha256(p)
    if got != HF_SHA256:
        sys.exit(f'weights sha256 mismatch: {got}')
    print('weights ok')


def needed_chunks(targets, chunk, shape):
    rc = np.rint(np.load(targets / 'raw_center.npy')).astype(np.int64)
    ch = set()
    for c in rc:
        lo = np.maximum(c - REACH, 0) // chunk
        hi = (np.minimum(c + REACH, np.array(shape)) - 1) // chunk
        for z in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for x in range(lo[2], hi[2] + 1):
                    ch.add((z, y, x))
    return sorted(ch)


def download_ct(zarr_dir, targets, workers):
    meta = json.loads(get(CT_URL + '.zarray'))
    assert meta['compressor'] is None and meta['dtype'] == '|u1', meta
    zarr_dir.mkdir(parents=True, exist_ok=True)
    (zarr_dir / '.zarray').write_text(json.dumps(meta, indent=2))
    chunk = np.array(meta['chunks'])
    sep = meta.get('dimension_separator', '.')
    keys = needed_chunks(targets, chunk, meta['shape'])
    full = int(np.prod(chunk))
    todo = [k for k in keys if not ((zarr_dir / sep.join(map(str, k))).exists()
                                    and (zarr_dir / sep.join(map(str, k))).stat().st_size == full)]
    print(f'CT: {len(keys)} chunks needed ({len(keys) * full / 1e9:.1f} GB), {len(todo)} to download -> {zarr_dir}', flush=True)

    def one(k):
        name = sep.join(map(str, k))
        data = get(CT_URL + name)
        if data is None:              # chunk absent on the server = all fill value (0); zarr reads it as zeros
            return 0
        p = zarr_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + '.part')
        tmp.write_bytes(data)
        tmp.rename(p)
        return len(data)

    t0, done, nbytes = time.time(), 0, 0
    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(one, k) for k in todo]):
            nbytes += f.result()
            done += 1
            if done % 50 == 0 or done == len(todo):
                dt = time.time() - t0
                print(f'  {done}/{len(todo)} chunks, {nbytes / 1e9:.2f} GB, {nbytes / 1e6 / max(dt, 1e-6):.0f} MB/s', flush=True)
    print('CT ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(HERE / 'data'))
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--skip_weights', action='store_true')
    ap.add_argument('--skip_ct', action='store_true')
    a = ap.parse_args()
    data = Path(a.data)
    if not a.skip_weights:
        download_weights(data / 'weights')
    if not a.skip_ct:
        download_ct(data / 'ct' / 'PHerc0139_9.362um.zarr', HERE / 'data' / 'targets', a.workers)


if __name__ == '__main__':
    main()
