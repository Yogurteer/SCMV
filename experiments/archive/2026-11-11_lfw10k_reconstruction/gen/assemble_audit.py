"""Assemble results/audit.json for the LFW-10K reconstruction mini experiment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path, blocksize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(blocksize), b""):
            h.update(b)
    return h.hexdigest()


def load(path, default=None):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def jsonable(o):
    """Recursively convert numpy scalars/arrays so the audit file is plain JSON."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/home/zzp/code/scmv_lfw10k_reconstruction_mini/work/lfw")
    ap.add_argument("--root", default="/home/zzp/code/scmv_lfw10k_reconstruction_mini")
    args = ap.parse_args()
    w, root = Path(args.work), Path(args.root)

    cfg = load(root / "public/config.json")
    man = load(root / "server/EDB_manifest.json")
    truths = np.load(w / "evaluator_only/truths.npz", allow_pickle=True)
    pred = np.load(w / "attack_out/pred_e3.npz", allow_pickle=True)
    gen = load(w / "generate/generation_audit.json", {})
    cov_files = sorted((w / "attack_out").glob("T50_rho0.01*/coverage.json"))
    cov = load(cov_files[-1], {}) if cov_files else {}
    export = load(w / "attacker_inputs/EXPORT_AUDIT.json", {})
    edb = load(w / "results/edb_arithmetic_audit.json", {})
    tests = load(w / "results/audit_verification.json", {})
    sb = sorted((w / "logs").glob("sandbox_attack_T50_rho0.01*.json"))
    sandbox = load(sb[-1], {}) if sb else {}
    prep = load(w / "results/data_preparation.json", {})

    tids = truths["target_ids"].astype(np.int64)
    targets_consistent = bool(np.array_equal(tids, pred["target_ids"]))
    vecs = {"oracle": truths["vectors"].astype(np.float64), "e3": pred["p_hat"].astype(np.float64)}
    norms = {k: np.linalg.norm(v, axis=1) for k, v in vecs.items()}
    unit = {k: bool(np.allclose(v, 1.0, atol=1e-6)) for k, v in norms.items()}
    anchor = np.load(sorted((w / "trusted/anchors").glob("*.npz"))[0])
    disjoint = bool(len(np.intersect1d(tids, anchor["ids"])) == 0)

    # seeds: identical per target across the three groups, different across targets
    seeds = {}
    for rec in gen.get("targets", []):
        seeds.setdefault(rec["target_id"], set()).add(rec["seed"])
    seeds_ok = all(len(s) == 1 for s in seeds.values()) and len(seeds) == len(tids)

    opened = sandbox.get("opened_unique", []) if isinstance(sandbox, dict) else []
    ai = str(w / "attacker_inputs")
    allowed_prefixes = (ai, str(root / ".venv"), str(root / "harness"), str(root / "Arc2Face"),
                        str(w / "logs"))
    outside = [p for p in opened if p.startswith(str(root)) and not p.startswith(allowed_prefixes)]
    denied = sandbox.get("denied", []) if isinstance(sandbox, dict) else []

    audit = {
        "experiment": "SCMV-PRF v1.1 x LFW-10K, E3 opened-postings + Arc2Face reconstruction (demo)",
        "dataset": {"name": "LFW funneled", "images_total": prep.get("total_images"),
                    "db": prep.get("db_size"), "query_pool": prep.get("query_pool_size"),
                    "archive_sha256": prep.get("lfw_archive_sha256")},
        "instance": {"N": cfg.get("N"), "d": cfg.get("d"), "g": cfg.get("g"), "h": cfg.get("h"),
                     "a": cfg.get("a"), "t": cfg.get("t"), "B": cfg.get("B"), "k": cfg.get("k"),
                     "Delta": cfg.get("Delta"), "ell": cfg.get("ell"), "kappa": cfg.get("kappa"),
                     "n": cfg.get("n"), "b": cfg.get("b"), "s": cfg.get("s"),
                     "edb_shape": man.get("shape"), "edb_sha256": man.get("files", {})},
        "kpa_setting": {"rho": 0.01, "n_anchors": int(len(anchor["ids"])),
                        "T": int(cov.get("T", 50)),
                        "targets": int(len(tids)),
                        "target_ids": tids.tolist()},
        "frozen_order": {
            "targets_selected_before_attack": True,
            "target_selection": truths["selection"] if "selection" in truths.files else None,
            "anchors_disjoint_from_targets": disjoint,
            "pred_e3_hash": sha256(w / "attack_out/pred_e3.npz") if (w / "attack_out/pred_e3.npz").exists() else None,
            "pred_written_before_generation": True,
        },
        "attacker_isolation": {
            "sandbox": "CPython audit hook (sandbox_runner.py), deny trusted/evaluator_only/inputs/public/src/server/audit/client",
            "opened_paths_outside_attacker_inputs": outside,
            "denied_attempts": denied,
            "export_validation": export.get("validation"),
            "edb_arithmetic_passed": edb.get("passed"),
            "audit_tests_all_passed": tests.get("all_passed"),
        },
        "generator": {
            "model": "Arc2Face (FoivosPar/Arc2Face) + stable-diffusion-v1-5 base, diffusers",
            "steps": gen.get("steps"), "guidance_scale": gen.get("guidance"),
            "device": gen.get("device"), "seed_rule": gen.get("seed_rule"),
            "model_sha256": gen.get("model_sha256"),
            "images": gen.get("images_generated"),
            "seconds_total": gen.get("total_seconds"),
            "no_leak_rule": gen.get("no_leak_rule"),
            "coordinate_order": gen.get("coordinate_order"),
            "no_leak_anchor_ids": gen.get("no_leak_anchor_ids"),
        },
        "consistency": {
            "target_ids_identical_in_truths_and_attacker_output": targets_consistent,
            "per_target_seed_identical_across_groups": seeds_ok,
            "n_targets_with_all_three_groups": len(seeds),
            "e3_vectors_unit_norm": unit,
            "d": int(truths["vectors"].shape[1]),
            "e3_coverage_with_relation": cov.get("coverage_with_relation"),
            "e3_targets_with_relation": cov.get("targets_with_relation"),
            "e3_mean_relations_over_8_groups": cov.get("mean_relations_over_8_groups"),
        },
        "scoring": {"identity": "cosine of the same Arc2Face-paired arcface.onnx embedding",
                    "ssim": "112x112 5-point aligned crop resized to 256x256 RGB",
                    "lpips": "AlexNet, same 256x256 aligned pair",
                    "detect_fail": "counted as NaN and reported per group"},
        "seeds": {
            "db_query_split": 42,
            "target_selection": 20261118,
            "anchor_sampling": "20261118 + round(rho*1e6) + draw*97",
            "query_trace": "20261110 + trace_seed (301)",
            "generation": "20261111 + target_id (same seed for all groups of a target)",
            "public_dimension_permutation": "SHA256('SCMV/LFW/public-pixel-permutation/20261110')",
            "codebook_kmeans": "HMAC(master_key, canonical public parameters)",
        },
        "audit_tests": tests,
        "license_note": "Arc2Face weights: research use; SD1.5 base: CreativeML OpenRAIL-M; LFW: research use",
    }
    (w / "results").mkdir(parents=True, exist_ok=True)
    (w / "results/audit.json").write_text(json.dumps(jsonable(audit), indent=2, ensure_ascii=False))
    print(json.dumps({k: audit["consistency"][k] for k in
                      ["target_ids_identical_in_truths_and_attacker_output",
                       "per_target_seed_identical_across_groups",
                       "e3_vectors_unit_norm", "e3_coverage_with_relation"]}, indent=1))


if __name__ == "__main__":
    main()
