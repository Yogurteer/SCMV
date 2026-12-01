#!/usr/bin/env python3
"""SCMV LFW reconstruction mini: evaluate and visualize the generated faces.

Inputs: result_manifest.csv with columns
        target_id,original_path,no_leak_path,e3_path,oracle_path
Recogniser: the SAME Arc2Face-paired WebFace42M `arcface.onnx` used for the database
features (detection from antelopev2, 5-point norm_crop 112x112 alignment for both the
identity embedding and the SSIM/LPIPS crop).

Dependency: numpy pandas pillow opencv-python scikit-image torch lpips matplotlib insightface onnxruntime
This script reads ground truth and MUST run only on the evaluator side.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--models-root', required=True, help="project root containing models/antelopev2")
    p.add_argument('--output', default='results')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--faces-root', default='.',
                   help="root that relative manifest paths are resolved against")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    import lpips
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model
    from insightface.utils import face_align

    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest, dtype={'target_id': str})
    mandatory = ['target_id', 'original_path', 'no_leak_path', 'e3_path', 'oracle_path']
    if any(c not in df.columns for c in mandatory):
        raise ValueError(f'Manifest columns required: {mandatory}')
    if len(df) != 16 or df['target_id'].duplicated().any():
        raise ValueError('This mini experiment requires exactly 16 unique fixed targets.')

    root = Path(args.models_root).resolve()
    if not (root / 'models' / 'antelopev2').exists():
        if root.name == 'models' and (root / 'antelopev2').exists():
            root = root.parent
        else:
            raise FileNotFoundError('Provide project root with models/antelopev2/ (incl. arcface.onnx)')
    device = 'cuda' if args.device == 'cuda' and torch.cuda.is_available() else 'cpu'
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' \
        else ['CPUExecutionProvider']
    # Arc2Face outputs are tight 512x512 crops: a 640x640 detector input upscales the face past
    # SCRFD's anchor range and misses it, so try several detector input sizes and keep the first hit.
    apps = {}

    def app_for(size):
        if size not in apps:
            a = FaceAnalysis(name='antelopev2', root=str(root), providers=providers,
                             allowed_modules=['detection'])
            a.prepare(ctx_id=0 if device == 'cuda' else -1, det_size=(size, size))
            apps[size] = a
        return apps[size]

    def detect(bgr):
        for size in (320, 640, 160):
            faces = app_for(size).get(bgr)
            if len(faces):
                return faces
        return []

    rec = get_model(str(root / 'models' / 'antelopev2' / 'arcface.onnx'), providers=providers)
    rec.prepare(ctx_id=0 if device == 'cuda' else -1)
    # lpips 0.1.4 calls torchvision's legacy alexnet(pretrained=True, requires_grad=False);
    # torchvision>=0.15 no longer accepts requires_grad, so drop it transparently.
    import torchvision.models as tvm
    _alexnet = tvm.alexnet

    def alexnet_compat(*a, **kw):
        kw.pop('requires_grad', None)
        return _alexnet(*a, **kw)

    tvm.alexnet = alexnet_compat
    perceptual = lpips.LPIPS(net='alex').to(device).eval()

    faces_root = Path(args.faces_root)

    def resolve(p):
        p = Path(str(p))
        return p if p.is_absolute() else faces_root / p

    def face_info(path):
        p = resolve(path)
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise FileNotFoundError(p)
        faces = detect(bgr)
        if len(faces) == 0:
            return None
        face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        if face.kps is None:
            return None
        z = np.asarray(rec.get(bgr, face), dtype=np.float32).ravel()
        z /= max(float(np.linalg.norm(z)), 1e-12)
        crop = face_align.norm_crop(bgr, landmark=face.kps, image_size=112)
        rgb = cv2.cvtColor(cv2.resize(crop, (256, 256)), cv2.COLOR_BGR2RGB)
        return {'z': z, 'rgb': rgb}

    def lpips_distance(a, b):
        def tensor(rgb):
            return torch.from_numpy(rgb.copy()).float().to(device).permute(2, 0, 1)[None] / 127.5 - 1.0
        with torch.no_grad():
            return float(perceptual(tensor(a), tensor(b)).item())

    groups = [('no_leak', 'no_leak_path'), ('e3', 'e3_path'), ('oracle', 'oracle_path')]
    rows = []
    fig, axes = plt.subplots(len(df), 4, figsize=(10, 2.22 * len(df)))
    for j, title in enumerate(['Ground truth (eval only)', 'No-leak', 'E3 opened postings',
                               'Oracle (eval only)']):
        axes[0, j].set_title(title, fontsize=10)
    for i, rec_row in df.iterrows():
        tid = rec_row['target_id']
        original = face_info(rec_row['original_path'])
        if original is None:
            raise RuntimeError(f'No face in target original {tid}. Fix sample selection before evaluation.')
        axes[i, 0].imshow(original['rgb'])
        axes[i, 0].set_ylabel(f'ID {tid}', fontsize=8, rotation=90)
        for j, (group, key) in enumerate(groups, start=1):
            g = face_info(rec_row[key])
            if g is None:
                axes[i, j].text(.5, .5, 'DETECT FAIL', ha='center', va='center',
                                transform=axes[i, j].transAxes)
                rows.append({'target_id': tid, 'group': group, 'detect_fail': 1,
                             'id_cos': np.nan, 'ssim': np.nan, 'lpips_alex': np.nan})
                continue
            a, b = original['rgb'], g['rgb']
            sim = float(np.dot(original['z'], g['z']))
            ssim = float(structural_similarity(a.astype(np.float32) / 255.0,
                                               b.astype(np.float32) / 255.0,
                                               data_range=1.0, channel_axis=2))
            lp = lpips_distance(a, b)
            axes[i, j].imshow(b)
            axes[i, j].set_xlabel(f'ID={sim:.2f}  S={ssim:.2f}  L={lp:.2f}', fontsize=7)
            rows.append({'target_id': tid, 'group': group, 'detect_fail': 0,
                         'id_cos': sim, 'ssim': ssim, 'lpips_alex': lp})
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout(h_pad=1.5, w_pad=.2)
    fig.savefig(outdir / 'reconstruction_grid.png', dpi=170, bbox_inches='tight')
    plt.close(fig)

    values = pd.DataFrame(rows)
    values.to_csv(outdir / 'metrics.csv', index=False)
    summ = values.groupby('group', sort=False).agg(
        n=('target_id', 'count'), detect_fail=('detect_fail', 'sum'),
        id_cos_mean=('id_cos', 'mean'), id_cos_std=('id_cos', 'std'),
        ssim_mean=('ssim', 'mean'), ssim_std=('ssim', 'std'),
        lpips_mean=('lpips_alex', 'mean'), lpips_std=('lpips_alex', 'std')).reset_index()
    summ['n_valid'] = summ['n'] - summ['detect_fail']
    summ.to_csv(outdir / 'summary.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, key, err, title in [
            (axes[0], 'id_cos_mean', 'id_cos_std', 'Identity cosine (higher better)'),
            (axes[1], 'ssim_mean', 'ssim_std', 'SSIM (higher better)'),
            (axes[2], 'lpips_mean', 'lpips_std', 'LPIPS-Alex (lower better)')]:
        x = np.arange(len(summ))
        ax.bar(x, summ[key].values, yerr=summ[err].fillna(0).values, capsize=3)
        ax.set_xticks(x, summ['group'].values, rotation=16)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(outdir / 'metrics_bar.png', dpi=180)
    plt.close(fig)

    with open(outdir / 'score_metadata.json', 'w', encoding='utf-8') as f:
        json.dump({'num_targets': len(df), 'groups': [g for g, _ in groups],
                   'score_recognizer': 'Arc2Face-paired WebFace42M arcface.onnx (antelopev2 detection, '
                                       'multi-scale detector input 320/640/160)',
                   'aligned_face_size': 112, 'metric_face_size': 256,
                   'lpips': 'AlexNet', 'detect_fail_as_nan': True,
                   'notes': 'Mini demo; identity similarity uses the conditioning family. '
                            'Background/pose variability influences SSIM/LPIPS.'}, f,
                  ensure_ascii=False, indent=2)
    print(summ.to_string(index=False))
    print('Saved:', outdir.resolve())


if __name__ == '__main__':
    main()
