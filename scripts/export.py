"""Export aligned GeoTIFF masks and run metadata for registered patches (§6, §10)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from shadowsense.data.registry import load_manifest
from shadowsense.inference import run_patch_inference


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GeoTIFF shadow mask and metadata for a patch.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--patch-id", type=str, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    df = load_manifest(args.manifest, verify=True)
    matches = df[df["patch_id"].astype(str) == args.patch_id]
    if matches.empty:
        raise SystemExit(f"Patch {args.patch_id!r} not found in manifest.")

    model_id = args.model_id or args.checkpoint.parent.name
    result, _ = run_patch_inference(
        patch_row=matches.iloc[0],
        checkpoint_path=args.checkpoint,
        model_id=model_id,
        artifacts_dir=args.artifacts_dir,
        device=args.device,
        include_eval=True,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
