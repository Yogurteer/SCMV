"""Arc2Face generation for the fixed groups (frozen generator, one image each).

Groups
  oracle : true target ArcFace vector                        (evaluator-only, not an attacker)
  e3     : p_hat produced by the frozen attacker output      (attacker capability, rho=1%)
  no_leak: a real anchor vector chosen by a target-independent rule
  <arm>  : optional sensitivity arms (e.g. e3_rho10 = E3 with 1,000 known anchors)

No prompt engineering, no seed search, no best-of-N, no latent optimisation: one image per
(target, group), identical generator settings and identical per-target seed across groups.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import re
from pathlib import Path

import numpy as np

# environment of this CPU-only box: protobuf 4+/7 from the shared site-packages breaks the
# transformers CLIP image-processor import chain unless the pure-python impl is selected.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
SEED0 = 20261111


def build_pipeline(models: Path, arc_repo: Path):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
    sys.path.insert(0, str(arc_repo))
    from arc2face import CLIPTextModelWrapper, project_face_embs
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    encoder = CLIPTextModelWrapper.from_pretrained(str(models), subfolder="encoder",
                                                  torch_dtype=torch.float16)
    unet = UNet2DConditionModel.from_pretrained(str(models), subfolder="arc2face",
                                                torch_dtype=torch.float16)
    pipe = StableDiffusionPipeline.from_pretrained(
        str(models / "sd15"), text_encoder=encoder, unet=unet, variant="fp16",
        torch_dtype=torch.float16, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe, project_face_embs


def generate(pipe, project, vec, seed, steps=25, guidance=3.0):
    import torch
    v = np.asarray(vec, dtype=np.float32).reshape(1, -1)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    id_emb = torch.tensor(v, dtype=torch.float16, device="cuda")
    prompt_embs = project(pipe, id_emb)
    img = pipe(prompt_embeds=prompt_embs, num_inference_steps=steps, guidance_scale=guidance,
               num_images_per_prompt=1,
               generator=torch.Generator(device="cuda").manual_seed(int(seed))).images[0]
    return img


def unpermute(vecs, perm):
    """Stored SCMV vectors live in the PUBLICLY permuted coordinate order; Arc2Face needs the
    original ArcFace coordinate order.  The permutation is public, so inverting it is part of
    the attacker's / evaluator's reconstruction, not extra leakage."""
    v = np.atleast_2d(np.asarray(vecs, dtype=np.float64))
    out = np.empty_like(v)
    out[:, perm] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "work" / "lfw"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--arc2face-repo", default=str(ROOT / "Arc2Face"))
    ap.add_argument("--groups", default="no_leak,e3,oracle")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--extra-e3", action="append", default=[],
                    help="additional E3 arm as name=relative/path/pred_e3.npz")
    ap.add_argument("--smoke", action="store_true", help="one image from a fixed unit vector")
    args = ap.parse_args()
    w = Path(args.work)
    models = Path(args.models)
    out = w / "generate"
    for g in ["no_leak", "e3", "oracle"]:
        (out / g).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pipe, project = build_pipeline(models, Path(args.arc2face_repo))
    load_s = time.time() - t0
    print(f"pipeline loaded in {load_s:.1f}s", flush=True)

    if args.smoke:
        rng = np.random.default_rng(SEED0)
        v = rng.normal(size=512)
        t = time.time()
        img = generate(pipe, project, v, SEED0, args.steps, args.guidance)
        dt = time.time() - t
        img.save(out / "smoke.png")
        print(f"SMOKE: 1 image in {dt:.1f}s ({args.steps} steps, cuda)")
        (out / "smoke.json").write_text(json.dumps(
            {"seconds_per_image": dt, "steps": args.steps, "device": "cuda",
             "load_seconds": load_s, "image": str(out / "smoke.png")}, indent=2))
        return

    truth = np.load(w / "evaluator_only" / "truths.npz", allow_pickle=True)
    targets = truth["target_ids"].astype(np.int64)
    p_true = truth["vectors"].astype(np.float64)
    pred = np.load(w / "attack_out" / "pred_e3.npz", allow_pickle=True)
    assert np.array_equal(pred["target_ids"], targets), "attacker targets != frozen targets"
    anchors = np.load(w / "trusted" / "anchors" / "rho0.01_draw0.npz")

    arms = [("e3", pred["p_hat"].astype(np.float64), "attack_out/pred_e3.npz")]
    for spec in args.extra_e3:
        name, rel = spec.split("=", 1)
        z = np.load(w / rel, allow_pickle=True)
        assert np.array_equal(z["target_ids"], targets), f"arm {name}: target ids differ"
        arms.append((name, z["p_hat"].astype(np.float64), rel))

    n_anchor = len(anchors["vectors"])
    vectors = {name: v for name, v, _ in arms}
    vectors["oracle"] = p_true
    anchor_choice = np.array([int(SEED0 + t) % n_anchor for t in targets])
    vectors["no_leak"] = anchors["vectors"][anchor_choice]

    audit = {"targets": [], "steps": args.steps, "guidance": args.guidance, "device": "cuda",
             "seed_rule": "20261111 + target_id", "model_sha256": {}, "failures": [],
             "no_leak_anchor_ids": anchors["ids"][anchor_choice].tolist(),
             "no_leak_rule": ("anchor index = (20261111 + target_id) mod n_anchor; depends only on the "
                              "anonymous target id, never on target features, identity, IMI or leakage"),
             "e3_arms": {name: rel for name, _, rel in arms},
             "load_seconds": load_s}
    audit_path = out / "generation_audit.json"
    prev = {}
    if audit_path.exists():
        try:
            prev = {(r["target_id"], r["group"]): r
                    for r in json.loads(audit_path.read_text()).get("targets", [])}
        except Exception:
            prev = {}
    # Recover records from the captured first-run log after an interrupted run.
    for logpath in [ROOT / 'results/generation.log']:
        if logpath.exists():
            for line in logpath.read_text(errors='replace').splitlines():
                m = re.match(r'\[\d+/\d+\] (\S+) target (\d+) ([0-9.]+)s', line)
                if m:
                    group, tid, seconds = m.group(1), int(m.group(2)), float(m.group(3))
                    prev.setdefault((tid, group), {'target_id': tid, 'group': group,
                        'seed': SEED0 + tid, 'seconds': seconds,
                        'path': str(Path('generate') / group / f'target_{tid:05d}.png'),
                        'recovered_from_first_run_log': True})
    for f in ["arc2face/diffusion_pytorch_model.safetensors", "encoder/pytorch_model.bin",
              "antelopev2/arcface.onnx", "sd15/unet/diffusion_pytorch_model.fp16.safetensors"]:
        p = models / f
        if p.exists():
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
            audit["model_sha256"][f] = h.hexdigest()

    # stored SCMV vectors are in the public permutation order -> undo it for Arc2Face
    perm = np.load(ROOT / "public" / "pixel_permutation.npy")
    vectors = {k: unpermute(v, perm) for k, v in vectors.items()}
    audit["coordinate_order"] = ("out[:, perm] = v applied to every 512-D input: the SCMV instance "
                                 "stores publicly permuted coordinates, the inverse permutation is public")

    all_groups = ["no_leak"] + [a[0] for a in arms] + ["oracle"]
    requested = args.groups.split(",")
    order = [g for g in all_groups if g in requested]
    for g in order:
        (out / g).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_done = 0
    for i, tid in enumerate(targets):
        seed = SEED0 + int(tid)
        for g in order:
            dst = out / g / f"target_{int(tid):05d}.png"
            if dst.exists():
                from PIL import Image
                with Image.open(dst) as existing:
                    existing.verify()
                rec = prev.get((int(tid), g))
                if rec is not None:
                    audit["targets"].append(rec)
                else:
                    raise RuntimeError(f'existing image lacks generation record: {dst}')
                print(f"skip existing {dst}", flush=True)
                continue
            t = time.time()
            img = generate(pipe, project, vectors[g][i], seed, args.steps, args.guidance)
            img.save(dst)
            dt = time.time() - t
            n_done += 1
            audit["targets"].append({"target_id": int(tid), "group": g, "seed": seed,
                                     "seconds": dt, "path": str(dst.relative_to(w))})
            print(f"[{i+1}/{len(targets)}] {g} target {tid} {dt:.1f}s "
                  f"(elapsed {time.time()-t0:.0f}s)", flush=True)
    audit["total_seconds"] = time.time() - t0
    audit["images_generated"] = n_done
    audit["all_groups"] = order
    (out / "generation_audit.json").write_text(json.dumps(audit, indent=2))

    def write_manifest(path, e3_group):
        with open(path, "w") as f:
            f.write("target_id,original_path,no_leak_path,e3_path,oracle_path\n")
            for i, tid in enumerate(targets):
                orig = truth["image_path"][i]
                if isinstance(orig, bytes):
                    orig = orig.decode()
                f.write(f"{int(tid)},{orig},generate/no_leak/target_{int(tid):05d}.png,"
                        f"generate/{e3_group}/target_{int(tid):05d}.png,"
                        f"generate/oracle/target_{int(tid):05d}.png\n")

    write_manifest(w / "result_manifest.csv", "e3")
    for name, _, _ in arms:
        if name != "e3":
            write_manifest(w / f"result_manifest_{name}.csv", name)
    print(f"generation done: {n_done} images in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
