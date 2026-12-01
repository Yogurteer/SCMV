"""Materialize one strictly bounded server/known-plaintext attack view."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work/lfw'

def link(src, dst):
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.stat(src).st_ino != os.stat(dst).st_ino:
            raise RuntimeError(f'Existing mismatched file {dst}')
    else:
        os.link(src, dst)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rho', choices=['0','0.001','0.01','0.05'], required=True)
    ap.add_argument('--T', type=int, required=True)
    ap.add_argument('--pressure', action='store_true')
    args = ap.parse_args()
    if args.T not in [0, 10, 50, 200, 1000]:
        raise ValueError('T not in fixed limited-run grid')
    if args.pressure and args.rho != '0.05':
        raise ValueError('Pressure anchor set requires rho=0.05')
    tag = ('pressure' if args.pressure else 'random') + '_rho' + args.rho + '_T' + str(args.T)
    out = WORK / 'views' / tag
    if out.exists():
        raise RuntimeError(f'View already exists: {out}')
    for sub in ['public/images', 'encrypted', 'anchors/images', 'traces/trace_301']:
        (out / sub).mkdir(parents=True, exist_ok=False)
    for name in ['Phat.npy', 'Tab.npz', 'buf.bin', 'EDB_manifest.json']:
        link(ROOT / 'server' / name, out / 'encrypted' / name)
    for src, dst in [('train_vectors.npy', 'train_vectors.npy'),
                     ('train_labels.npy', 'train_labels.npy'),
                     ('pixel_permutation.npy', 'permutation.npy')]:
        link(ROOT / 'public' / src, out / 'public' / dst)
    if (ROOT / 'public/proxy_codebooks.npz').exists():
        link(ROOT / 'public/proxy_codebooks.npz', out / 'public/proxy_codebooks.npz')
    for i in range(10000):
        link(ROOT / 'public/train_images' / f'{i:05d}.jpg', out / 'public/images' / f'{i:05d}.jpg')
    source = ('rho0.05_pressure.npz' if args.pressure else f'rho{args.rho}_draw0.npz')
    z = np.load(WORK / 'trusted/anchors' / source)
    ids = z['ids'].astype(np.int64)
    np.savez(out / 'anchors/anchors.npz', ids=ids, vectors=z['vectors'], labels=z['true_labels'])
    for i, path in zip(ids, z['image_path']):
        link(ROOT / str(path), out / 'anchors/images' / f'{int(i):05d}.jpg')
    np.save(out / 'target_ids.npy', np.setdiff1d(np.arange(20000, dtype=np.int64), ids))
    for t in range(args.T):
        link(WORK / 'trusted/traces/trace_301' / f'leak_q{t:04d}.npz',
             out / 'traces/trace_301' / f'leak_q{t:04d}.npz')
    if args.T:
        history = json.loads((WORK / 'trusted/traces/server_run.json').read_text())['queries']
        if len(history) < args.T:
            raise RuntimeError('Server history is shorter than the requested prefix')
        (out / 'traces/trace_301/server_metadata.json').write_text(json.dumps(history[:args.T]))
    cfg = json.loads((ROOT / 'public/config.json').read_text())
    safe = {k: cfg[k] for k in ['N','d','g','h','a','H','t','B','k','p','Delta','ell','kappa','n','b','s','e']}
    safe.update(T=args.T, rho=float(args.rho), anchor_count=len(ids), pressure=args.pressure,
                centroid_rows=800, center_rows=800)
    (out / 'manifest.json').write_text(json.dumps(safe, indent=2))
    print(json.dumps({'view': tag, 'anchors': len(ids), 'traces': args.T,
                      'public_images': 10000, 'unknown_records': 20000-len(ids)}), flush=True)

if __name__ == '__main__':
    main()
