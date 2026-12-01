"""Freeze target IDs and nested aligned KPA anchors, exclusively on trusted side."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work/lfw'
def main():
    w = WORK
    for d in ['trusted/anchors', 'evaluator_only', 'trusted/traces', 'results']:
        (w / d).mkdir(parents=True, exist_ok=True)
    out = w / 'evaluator_only/truths.npz'
    if out.exists():
        raise RuntimeError('Refusing to overwrite frozen targets')
    z = np.load(ROOT / 'inputs/db_provenance.npz')
    labels, sources, paths = z['label'], z['source_image_id'], z['image_path']
    vectors = np.load(ROOT / 'inputs/db.npy', mmap_mode='r')
    identities = np.unique(labels)
    if len(identities) != 1000 or len(labels) != 20000:
        raise RuntimeError('Unexpected main DB scale')
    seed = hashlib.sha256((ROOT / 'trusted/selection_seed.bin').read_bytes() + b'targets-and-anchors').digest()
    rng = np.random.default_rng(int.from_bytes(seed[:16], 'big'))
    targets = np.sort(np.array([rng.choice(np.flatnonzero(labels == y)) for y in identities], dtype=np.int64))
    pool = np.setdiff1d(np.arange(len(labels), dtype=np.int64), targets)
    order = rng.permutation(pool)
    for rho, n in [(0.0, 0), (0.001, 20), (0.01, 200), (0.05, 1000)]:
        ids = np.sort(order[:n]); suffix = f'rho{rho:g}_draw0'
        np.savez(w / 'trusted/anchors' / f'{suffix}.npz', ids=ids,
                 vectors=np.asarray(vectors[ids], dtype=np.float64), true_labels=labels[ids],
                 image_path=paths[ids], source_train_id=sources[ids])
    chosen = []
    targetset = set(targets.tolist())
    for y in identities:
        candidates = np.array([i for i in np.flatnonzero(labels == y) if int(i) not in targetset])
        chosen.append(int(rng.choice(candidates)))
    ids = np.sort(np.array(chosen, dtype=np.int64))
    np.savez(w / 'trusted/anchors/rho0.05_pressure.npz', ids=ids,
             vectors=np.asarray(vectors[ids], dtype=np.float64), true_labels=labels[ids],
             image_path=paths[ids], source_train_id=sources[ids])
    np.savez(out, target_ids=targets, vectors=np.asarray(vectors[targets], dtype=np.float64),
             image_path=paths[targets], labels=labels[targets], source_train_id=sources[targets])
    # This list never goes into the attacker's allowed view.
    np.save(w / 'trusted/targets.npy', targets)
    np.save(w / 'trusted/target_identities.npy', labels[targets])
    info = {'targets': len(targets), 'unique_target_identities': len(np.unique(labels[targets])),
            'anchor_counts': [0, 20, 200, 1000], 'pressure_anchors': len(ids),
            'record_identities_are_numeric': True}
    (w / 'trusted/setup_audit.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)

if __name__ == '__main__':
    main()
