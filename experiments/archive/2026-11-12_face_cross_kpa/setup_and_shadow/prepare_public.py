"""Create a numeric-name public LFW corpus matching frozen training vectors."""
from pathlib import Path
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
def main():
    prov = np.load(ROOT / 'trusted/lfw_public_provenance.npz')
    vectors = np.load(ROOT / 'public/train_vectors.npy', mmap_mode='r')
    if len(prov['label']) != 10000 or vectors.shape != (10000, 512):
        raise RuntimeError('Unexpected public data alignment')
    out = ROOT / 'public/train_images'
    out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(prov['image_path']):
        src = ROOT / str(path)
        dst = out / f'{i:05d}.jpg'
        if not src.is_file():
            raise FileNotFoundError(src)
        if not dst.exists():
            os.link(src, dst)
    # Labels are integer aliases only; original names do not appear in exported files.
    raw = np.asarray(prov['label'], dtype=np.int64)
    _, aliases = np.unique(raw, return_inverse=True)
    np.save(ROOT / 'public/train_labels.npy', aliases.astype(np.int32))
    (ROOT / 'results/public_preparation.json').write_text(json.dumps({
        'images': len(raw), 'vectors': list(vectors.shape),
        'identities': int(len(np.unique(aliases))), 'numeric_aliases_only': True,
        'origin': 'LFW original archive, previously mislabeled as funneled'}, indent=2))
    print('PUBLIC_CORPUS_READY', len(raw), flush=True)

if __name__ == '__main__':
    main()
