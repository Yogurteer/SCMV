"""New independently keyed formal run after shadow selection was frozen."""
from pathlib import Path
import json,shutil,os,secrets,hashlib
R=Path(__file__).resolve().parent;S=R/'formal2'
sel=R/'attack_selection.json';assert sel.exists()
if S.exists():raise RuntimeError('formal2 already exists')
for d in ['src','harness/src','gen','inputs','public','client','server','audit','results','trusted','work/lfw/logs']:(S/d).mkdir(parents=True,exist_ok=True)
for d in ['src','harness/src','gen']:
    for p in (R/d).iterdir():
        if p.is_file():shutil.copy2(p,S/d/p.name)
for name in ['setup_cross.py','export_cross_view.py','attack_cross.py','attack_public_cross.py','score_cross.py','score_pairs.py','run_grid.sh']:shutil.copy2(R/name,S/name)
for name in ['db.npy','db_quantized.npy','db_provenance.npz','lfw_original.npz']:os.link(R/'inputs'/name,S/'inputs'/name)
for name in ['train_vectors.npy','train_labels.npy','pixel_permutation.npy','proxy_codebooks.npz','config.json']:os.link(R/'public'/name,S/'public'/name)
for name in ['references.npz','calibration.npz','shadow.npz']:os.link(R/'trusted'/name,S/'trusted'/name)
(S/'trusted/images').symlink_to(R/'trusted/images',target_is_directory=True)
(S/'public/train_images').symlink_to(R/'public/train_images',target_is_directory=True)
(S/'models').symlink_to(R/'models',target_is_directory=True)
(S/'Arc2Face').symlink_to(R/'Arc2Face',target_is_directory=True)
(S/'venv').symlink_to(R/'venv',target_is_directory=True)
(S/'trusted/selection_seed.bin').write_bytes(secrets.token_bytes(16));(S/'trusted/selection_seed.bin').chmod(0o600)
shutil.copy2(sel,S/'attack_selection.json');shutil.copy2(R/'attack_selection.sha256',S/'attack_selection.sha256')
for p in [S/'harness/src/instances.py',S/'run_grid.sh']:
    p.write_text(p.read_text().replace(str(R),str(S)))
print(json.dumps({'root':str(S),'selection_sha256':hashlib.sha256(sel.read_bytes()).hexdigest(),'new_key_pending':True,'database_source':'same CelebA private pool, newly sampled targets and anchors'}),flush=True)
