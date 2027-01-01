"""FastAPI local inference service matching §6 API contract and error policy."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from shadowsense.data.registry import load_manifest
from shadowsense.inference import (
    resolve_checkpoint,
    resolve_registered_artifact,
    run_patch_inference,
)


class PredictRequest(BaseModel):
    patch_id: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    include_eval: bool = True


def create_app(
    manifest_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> FastAPI:
    """Create configured FastAPI app sharing Python inference logic with Streamlit."""
    app = FastAPI(
        title="ShadowSense AI Inference Service",
        version="0.1.0",
        description="Local inference and artifact registry service (training remains offline).",
    )
    cors_origins_raw = os.getenv("SHADOWSENSE_CORS_ORIGINS", "*")
    cors_origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    m_path = Path(manifest_path or os.environ.get("SHADOWSENSE_MANIFEST", "manifests/smoke_manifest.parquet"))
    mdl_dir = Path(models_dir or os.environ.get("SHADOWSENSE_MODELS_DIR", "artifacts/runs"))
    art_dir = Path(artifacts_dir or os.environ.get("SHADOWSENSE_ARTIFACTS_DIR", "artifacts"))

    def _get_manifest() -> pd.DataFrame:
        if not m_path.exists():
            raise HTTPException(status_code=503, detail=f"Manifest not found: {m_path}")
        return load_manifest(m_path, verify=False)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "research_prototype",
            "manifest_exists": m_path.exists(),
        }

    @app.get("/patches")
    def list_patches(
        split: str | None = Query(default=None, pattern="^(train|val|test)$"),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        df = _get_manifest()
        if split is not None:
            df = df[df["split"] == split]
        total = len(df)
        page = df.iloc[offset : offset + limit]
        records = page.where(pd.notna(page), None).to_dict(orient="records")
        return {"total": total, "offset": offset, "limit": limit, "items": records}

    @app.get("/patches/{patch_id}")
    def get_patch(patch_id: str) -> dict[str, Any]:
        df = _get_manifest()
        matches = df[df["patch_id"].astype(str) == patch_id]
        if matches.empty:
            raise HTTPException(status_code=404, detail=f"Unknown patch_id: {patch_id}")
        rec = matches.iloc[0].where(pd.notna(matches.iloc[0]), None).to_dict()
        return rec

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        df = _get_manifest()
        matches = df[df["patch_id"].astype(str) == req.patch_id]
        if matches.empty:
            raise HTTPException(status_code=404, detail=f"Unknown patch_id: {req.patch_id}")

        try:
            ckpt_path = resolve_checkpoint(req.model_id, models_dir=mdl_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            result, _ = run_patch_inference(
                patch_row=matches.iloc[0],
                checkpoint_path=ckpt_path,
                model_id=req.model_id,
                artifacts_dir=art_dir,
                include_eval=req.include_eval,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

        return {
            "run_id": result.run_id,
            "patch_id": result.patch_id,
            "model_id": result.model_id,
            "variant": result.variant,
            "checkpoint_sha256": result.checkpoint_sha256,
            "input_product": result.input_product,
            "original_shape": result.original_shape,
            "crs": result.crs,
            "transform": result.transform,
            "geometry_status": result.geometry_status,
            "geometry_reason": result.geometry_reason,
            "partial_context": result.partial_context,
            "partial_context_warning": result.partial_context_warning,
            "context_coverage": result.context_coverage,
            "zero_support_fraction": result.zero_support_fraction,
            "mask_artifact": result.mask_artifact,
            "probability_artifact": result.probability_artifact,
            "mode": result.mode,
            "eval_metrics": result.eval_metrics,
        }

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        meta_path = art_dir / "exports" / run_id / f"meta-{run_id}.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    @app.get("/artifacts/{artifact_id}")
    def get_artifact(artifact_id: str) -> FileResponse:
        # Restrict reads strictly to registered artifact paths (§6 Error Policy)
        p = resolve_registered_artifact(artifact_id, artifacts_dir=art_dir)
        if p is None:
            raise HTTPException(status_code=404, detail=f"Unknown artifact_id: {artifact_id}")
        media_type = "image/tiff" if p.suffix.lower() in {".tif", ".tiff"} else "image/png"
        return FileResponse(path=p, media_type=media_type, filename=p.name)

    return app


app = create_app()
