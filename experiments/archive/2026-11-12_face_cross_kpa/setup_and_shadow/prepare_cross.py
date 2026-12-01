"""Prepare a cross-dataset instance; all identity labels are integers.

Inputs are verified CelebA parquet shards and the frozen public LFW embeddings.
This script must run only on the trusted preparation side.
"""
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import secrets
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from common import CFG, normalize, quantize, sha_file, json_write

_det = None
_rec = None

def init_worker():
    global _det, _rec
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    try:
        cpus = sorted(os.sched_getaffinity(0))
        worker = (mp.current_process()._identity or (1,))[0] - 1
        available = cpus[:min(16, len(cpus))]
        subset = available[(worker * 2) % len(available):((worker * 2) % len(available)) + 2]
        os.sched_setaffinity(0, subset)
    except (AttributeError, OSError):
        pass
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model
    from insightface.model_zoo import model_zoo
    import onnxruntime as ort
    # InsightFace's get_model does not forward session options. Set explicit
    # session thread limits to prevent eight workers from each using the host.
    base_session = model_zoo.PickableInferenceSession
    class LimitedSession(base_session):
        def __init__(self, model_path, **kwargs):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            super().__init__(model_path, sess_options=opts, **kwargs)
    model_zoo.PickableInferenceSession = LimitedSession
    _det = FaceAnalysis(name='antelopev2', root=str(ROOT),
                        providers=['CPUExecutionProvider'], allowed_modules=['detection'])
    _det.prepare(ctx_id=-1, det_size=(320, 320))
    _rec = get_model(str(ROOT / 'models/antelopev2/arcface.onnx'),
                     providers=['CPUExecutionProvider'])
    _rec.prepare(ctx_id=-1)

def extract(item):
    import cv2
    idx, data = item
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return idx, None, None
        faces = _det.get(img)
        if not faces:
            return idx, None, None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        z = np.asarray(_rec.get(img, face), dtype=np.float32).reshape(-1)
        if z.size != 512 or not np.isfinite(z).all() or np.linalg.norm(z) < 1e-6:
            return idx, None, None
        return idx, z, float(face.det_score)
    except Exception:
        return idx, None, None

def main():
    t0 = time.time()
    files = sorted((ROOT / 'data').glob('celeba_[0-6].parquet.part'))
    if len(files) != 7:
        raise RuntimeError('Expected seven complete, independently hash-verified shards')
    checks = [
      '9f349da30bb755c3af41929270d6c5560121dd09121616980f05cb4e7b00b988',
      '5e6f2800d1ba6653072340daea433a9eb09b1c25d6a60d16158396e45f9f67ee',
      '57728860cfa53a153f90d5ef9e0af96d946209c3add1e484ace6560922d92551',
      'c676ff8b9290037f8228a58e69276bd5886cf5d5ca22926cdc7d39fdbbc3fac4',
      '94fdfb5f8f95011680eac2c454a18035411678a9e143ef476160e68771cf32bb',
      '0d83c60365c00cf466f2f55a8d36092c7982526218bf6884dd9334f41f96100c',
      '0c80fe536cb1d4239c2f7ada134da9858968c66023bc6a2976a8bc05b04fcf36',
    ]
    for p, expected in zip(files, checks):
        if sha_file(p) != expected:
            raise RuntimeError(f'SHA256 mismatch: {p.name}')
    if (ROOT / 'inputs/db.npy').exists():
        raise RuntimeError('Existing DB: refusing overwrite')
    parts = [pq.read_table(p, columns=['image', 'celeb_id']) for p in files]
    table = pa.concat_tables(parts)
    labels = table['celeb_id'].to_numpy().astype(np.int64)
    people, counts = np.unique(labels, return_counts=True)
    eligible = people[counts >= 24]
    if len(eligible) < 1100:
        raise RuntimeError(f'Only {len(eligible)} identities with >=24 images')
    seed_path = ROOT / 'trusted/selection_seed.bin'
    if not seed_path.exists():
        seed_path.write_bytes(secrets.token_bytes(16)); seed_path.chmod(0o600)
    seed = int.from_bytes(seed_path.read_bytes(), 'big')
    rng = np.random.default_rng(seed)
    candidates = rng.permutation(eligible)
    # Keep Arrow chunks separate: concatenating >2 GiB of binary image payloads
    # overflows the 32-bit offsets used by this dataset's image column.
    imgcol = table['image']
    images_dir = ROOT / 'trusted/images'
    images_dir.mkdir(parents=True, exist_ok=True)
    perm = np.load(ROOT / 'public/pixel_permutation.npy')
    groups = []
    invalid = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=8, initializer=init_worker) as pool:
        for ci, identity in enumerate(candidates):
            idx = np.flatnonzero(labels == identity)
            idx = rng.permutation(idx)
            found = []
            for lo in range(0, len(idx), 28):
                part = idx[lo:lo+28]
                items = [(int(j), imgcol[int(j)].as_py()['bytes']) for j in part]
                for j, z, score in pool.map(extract, items, chunksize=2):
                    if z is not None and len(found) < 24:
                        found.append((j, z, score))
                    elif z is None:
                        invalid += 1
                if len(found) == 24:
                    break
            if len(found) == 24:
                for j, _, _ in found:
                    (images_dir / f'{j:07d}.jpg').write_bytes(imgcol[j].as_py()['bytes'])
                groups.append((int(identity), found))
            if (ci + 1) % 20 == 0:
                print('identities_processed', ci + 1, 'eligible', len(groups), 'seconds', round(time.time()-t0), flush=True)
            if len(groups) == 1100:
                break
        if len(groups) < 1100:
            raise RuntimeError(f'Only {len(groups)} valid identities; stop without downsizing')
        used = {x[0] for x in groups}
        cal_ids = rng.permutation([int(x) for x in people[counts >= 4] if int(x) not in used])
        calibration = []
        for identity in cal_ids:
            idx = rng.permutation(np.flatnonzero(labels == identity))
            found = []
            for lo in range(0, len(idx), 12):
                items = [(int(j), imgcol[int(j)].as_py()['bytes']) for j in idx[lo:lo+12]]
                for j, z, score in pool.map(extract, items, chunksize=2):
                    if z is not None and len(found) < 4:
                        found.append((j, z, score))
                if len(found) == 4:
                    break
            if len(found) == 4:
                for j, _, _ in found:
                    (images_dir / f'{j:07d}.jpg').write_bytes(imgcol[j].as_py()['bytes'])
                calibration.append((int(identity), found))
            if len(calibration) == 250:
                break
    if len(calibration) < 250:
        raise RuntimeError('Insufficient calibration identities')
    db = [(y, *v) for y, group in groups[:1000] for v in group[:20]]
    db = [db[i] for i in rng.permutation(len(db))]
    emb = np.stack([v[2] for v in db]); vectors = normalize(emb, perm)
    np.save(ROOT / 'inputs/db.npy', vectors)
    np.save(ROOT / 'inputs/db_quantized.npy', quantize(vectors))
    np.savez(ROOT / 'inputs/db_provenance.npz',
      source_image_id=np.array([v[1] for v in db]), label=np.array([v[0] for v in db]),
      image_path=np.array([f'trusted/images/{v[1]:07d}.jpg' for v in db]),
      det_score=np.array([v[3] for v in db]))
    qs = [(y, *v) for y, group in groups[:1000] for v in group[20:22]]
    refs = [(y, *v) for y, group in groups[:1000] for v in group[22:24]]
    np.savez(ROOT / 'inputs/lfw_original.npz', x_test=np.stack([v[2] for v in qs]),
             y_test=np.array([v[0] for v in qs]), image_id=np.array([v[1] for v in qs]))
    np.savez(ROOT / 'trusted/references.npz', embeddings=np.stack([v[2] for v in refs]),
             labels=np.array([v[0] for v in refs]), image_id=np.array([v[1] for v in refs]))
    for name, data in [('shadow', groups[1000:]), ('calibration', calibration)]:
        flat = [(y, *v) for y, group in data for v in group]
        np.savez(ROOT / f'trusted/{name}.npz', labels=np.array([v[0] for v in flat]),
                 image_id=np.array([v[1] for v in flat]), embeddings=np.stack([v[2] for v in flat]))
    cfg = dict(CFG); cfg.pop('dataset_seed', None)
    cfg.update(numpy_version=np.__version__, train_sha256=sha_file(ROOT/'public/train_vectors.npy'),
               training_fixed_threads=cfg['threads'], feature='ArcFace 512D', private_dataset='CelebA')
    json_write(ROOT/'public/config.json', cfg)
    json_write(ROOT/'results/data_preparation.json', {'private_records': len(db), 'main_identities': 1000,
      'query_images': len(qs), 'reference_images': len(refs), 'shadow_identities': 100,
      'calibration_identities': len(calibration), 'failed_detections': invalid,
      'identity_field': 'numeric dataset identity only', 'source_shards_sha256': checks,
      'seconds': time.time()-t0})
    print('PREPARATION_COMPLETE', flush=True)

if __name__ == '__main__':
    main()
