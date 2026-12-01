"""Delivery manifest for the leakage experiment directory (sizes + sha256)."""
import hashlib
import json
from pathlib import Path

from leak_common import FIG, OUT, RAW, REF, RES, VIEWS, log


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect(pattern_dirs):
    files = []
    for d, pats in pattern_dirs:
        for pat in pats:
            for p in sorted(Path(d).glob(pat)):
                if p.is_file():
                    files.append(p)
    return files


groups = [
    ("报告", [(RES, ["SCMV_PRF_v1_1_MNIST_泄露实验报告.md", "SCMV_PRF_v1_1_MNIST_泄露实验报告.html",
                    "config.md", "config_checks.json"])]),
    ("实验 A 指标", [(RES, ["static_metrics.csv", "static_metrics_rounded.csv", "static_probe.json",
                          "static_pc_anova.csv", "expA_sample_ids.npy"])]),
    ("实验 B 指标", [(RES, ["leakage_coverage.csv", "neighbor_recall.csv", "reconstruction_metrics.csv",
                          "reconstruction_robustness.csv", "reconstruction_robustness_n500.csv",
                          "gw_weight_sensitivity.csv", "gw_weight_sensitivity_n500.csv",
                          "purity_confound_check.json", "robustness_summary.json",
                          "robustness_summary_n500.json", "attack_summary_main.json",
                          "reconstruction_summary_main.json", "query_campaign_main.json",
                          "server_run_main.json", "pool_reservation_main.json",
                          "target_ids_main.npy", "true_top10_targets_main.npy"])]),
    ("图表", [(FIG, ["*.png"])]),
    ("攻击视图", [(VIEWS, ["*.npz"])]),
    ("参考集", [(REF, ["*.npz"])]),
    ("脚本", [(OUT / "src", ["*.py"])]),
    ("日志", [(OUT, ["logs_*.log", "setup_venv.log"])]),
]

manifest = {"root": str(OUT), "generated": "leak_eval_20261110", "groups": {}}
total = 0
for name, dirs in groups:
    entries = []
    for p in collect(dirs):
        entries.append({"path": str(p.relative_to(OUT)).replace("\\", "/"),
                        "bytes": p.stat().st_size, "sha256": sha(p)})
        total += p.stat().st_size
    manifest["groups"][name] = entries

raw_files = sorted(RAW.glob("leak_q*.npz"))
manifest["raw_leakage_views"] = {
    "count": len(raw_files),
    "bytes_total": sum(p.stat().st_size for p in raw_files),
    "example_first": {"path": raw_files[0].name, "sha256": sha(raw_files[0]),
                      "bytes": raw_files[0].stat().st_size} if raw_files else None,
    "example_last": {"path": raw_files[-1].name, "sha256": sha(raw_files[-1]),
                     "bytes": raw_files[-1].stat().st_size} if raw_files else None,
}
manifest["total_bytes_listed"] = total
(OUT / "DELIVERY_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
log(f"manifest written: {sum(len(v) for v in manifest['groups'].values())} files listed, "
    f"{len(raw_files)} raw leakage records")
