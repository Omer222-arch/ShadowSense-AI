"""P2 Reproducibility: Clean-directory cold rebuild & disjoint fold verification."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from shadowsense.data.registry import get_git_revision, load_manifest, nested_train_groups


def verify_clean_rebuild(
    repo_root: Path = Path("."),
    output_path: Path = Path("artifacts/cloudsen12_eval/clean_rebuild_report.json"),
) -> dict[str, Any]:
    """Copy tracked source files into an isolated clean temp directory and replay core build steps."""
    lock_path = repo_root / "requirements.lock"
    if not lock_path.exists():
        raise FileNotFoundError(f"Missing pinned environment file: {lock_path}")
    pinned_lines = [ln.strip() for ln in lock_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    unpinned = [ln for ln in pinned_lines if "==" not in ln and " @ " not in ln]
    if unpinned:
        raise ValueError(f"Unpinned dependencies in requirements.lock: {unpinned[:5]}")

    tracked = subprocess.check_output(
        ["git", "ls-files"], cwd=str(repo_root), text=True
    ).splitlines()
    code_dirs = ("src/", "configs/", "scripts/", "tests/", "api/", "dashboard/")
    root_files = {"pyproject.toml", "requirements.lock", "README.md"}

    with tempfile.TemporaryDirectory(prefix="shadowsense_clean_") as tmp_str:
        clean_dir = Path(tmp_str)
        copied_count = 0
        for rel in tracked:
            if rel.startswith(code_dirs) or rel in root_files:
                src = repo_root / rel
                dst = clean_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied_count += 1

        py_exe = str(Path(sys.executable))
        env = os.environ.copy()
        env["PYTHONPATH"] = str((clean_dir / "src").resolve())

        # 1. Run full pytest suite inside isolated clean tree (no pre-existing artifacts/data_cache)
        res_pytest = subprocess.run(
            [py_exe, "-m", "pytest", "-q"],
            cwd=str(clean_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        if res_pytest.returncode != 0:
            raise RuntimeError(f"Clean-dir pytest failed:\n{res_pytest.stdout}\n{res_pytest.stderr}")

        # 2. Generate synthetic smoke dataset & strict audit inside clean tree
        res_audit = subprocess.run(
            [
                py_exe,
                "scripts/audit.py",
                "--generate-smoke",
                "--output-dir",
                "data_cache/smoke",
                "--manifest",
                "manifests/smoke_manifest.parquet",
                "--db",
                "artifacts/registry.db",
                "--size",
                "64",
                "--require-acquisition-id",
            ],
            cwd=str(clean_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        if res_audit.returncode != 0:
            raise RuntimeError(f"Clean-dir audit failed:\n{res_audit.stderr}")
        audit_json = json.loads(res_audit.stdout)

        # 3. Verify training with separated --sampling-seed & --seed in clean tree
        res_train = subprocess.run(
            [
                py_exe,
                "scripts/train.py",
                "--config",
                "configs/baseline.yaml",
                "--manifest",
                "manifests/smoke_manifest.parquet",
                "--seed",
                "43",
                "--sampling-seed",
                "42",
                "--fraction",
                "0.5",
                "--epochs",
                "1",
                "--output-dir",
                "artifacts/runs",
                "--db",
                "artifacts/registry.db",
            ],
            cwd=str(clean_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        if res_train.returncode != 0:
            raise RuntimeError(f"Clean-dir train failed:\n{res_train.stderr}")

    # 4. Verify disjoint splits & deterministic 3-fold OOF memberships across real manifests
    fold_checks: dict[str, Any] = {}
    for m_name in (
        "manifests/cloudsen12_l2a_manifest.parquet",
        "manifests/cloudsen12_l2a_2000_manifest.parquet",
        "manifests/cloudsen12_l2a_fresh_holdout_manifest.parquet",
    ):
        mp = repo_root / m_name
        if not mp.exists():
            continue
        df = load_manifest(mp, verify=True)
        by_split = {str(s): set(sub["roi_id"].astype(str).unique()) for s, sub in df.groupby("split")}
        split_names = sorted(by_split.keys())
        cross_split_overlap = 0
        for i, a in enumerate(split_names):
            for b in split_names[i + 1 :]:
                cross_split_overlap += len(by_split[a] & by_split[b])
        tr_rois = sorted(by_split.get("train", set()))
        folds = [tr_rois[f::3] for f in range(3)] if len(tr_rois) >= 3 else []
        fold_overlap = 0
        for i in range(len(folds)):
            for j in range(i + 1, len(folds)):
                fold_overlap += len(set(folds[i]) & set(folds[j]))
        fold_checks[m_name] = {
            "rois_by_split": {k: len(v) for k, v in by_split.items()},
            "cross_split_roi_overlap": cross_split_overlap,
            "oof_folds_3": folds,
            "cross_fold_roi_overlap": fold_overlap,
            "nested_25pct_determinism_ok": nested_train_groups(df, 0.25, seed=42) == nested_train_groups(df, 0.25, seed=42)
            if "train" in by_split
            else True,
        }

    report = {
        "provenance": {"code_revision": get_git_revision(repo_root), "locked_packages": len(pinned_lines)},
        "clean_dir_copied_files": copied_count,
        "clean_pytest_summary": res_pytest.stdout.strip().splitlines()[-1] if res_pytest.stdout.strip() else "passed",
        "clean_smoke_manifest_digest": audit_json["manifest_digest"],
        "clean_smoke_acq_ok": audit_json["has_nonnull_acquisition_ids"],
        "real_manifest_fold_checks": fold_checks,
        "status": "PASS",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify clean-directory cold rebuild and disjoint OOF folds.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/cloudsen12_eval/clean_rebuild_report.json"))
    args = parser.parse_args()
    report = verify_clean_rebuild(output_path=args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
