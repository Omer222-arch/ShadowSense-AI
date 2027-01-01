"""Local Streamlit inspection dashboard calling the shared Python inference service (§8)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio.io import MemoryFile
import streamlit as st

CLEAR, THICK_CLOUD, THIN_CLOUD, SHADOW, IGNORE = 0, 1, 2, 3, 255

st.set_page_config(page_title="ShadowSense AI", layout="wide")

CLASS_COLORS = ["#2e7d32", "#ffffff", "#b3e5fc", "#6a1b9a"]  # clear, thick, thin, shadow
CLASS_CMAP = mcolors.ListedColormap(CLASS_COLORS)
CLASS_NORM = mcolors.BoundaryNorm([0, 1, 2, 3, 4], CLASS_CMAP.N)


def _rgb_preview(image: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Create stretched B04/B03/B02 RGB preview with nodata masked out."""
    rgb = np.stack([image[2], image[1], image[0]], axis=-1).astype(np.float32)
    valid_vals = rgb[valid_mask]
    if valid_vals.size > 0:
        lo, hi = np.percentile(valid_vals, [2, 98])
        hi = max(hi, lo + 1.0)
        rgb = np.clip((rgb - lo) / (hi - lo), 0.0, 1.0)
    else:
        rgb = np.zeros_like(rgb)
    rgb[~valid_mask] = 0.15
    return rgb


def _plot_raster(
    arr: np.ndarray,
    title: str,
    extent: tuple[float, float, float, float],
    is_categorical: bool = False,
    cmap: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
    legend_note: str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    if is_categorical:
        masked = np.ma.masked_where(arr == IGNORE, arr)
        cmap_obj = CLASS_CMAP.copy()
        cmap_obj.set_bad(color="#263238")
        ax.imshow(masked, cmap=cmap_obj, norm=CLASS_NORM, extent=extent, interpolation="nearest")
    elif arr.ndim == 3:
        ax.imshow(arr, extent=extent)
    else:
        masked = np.ma.masked_where(arr < 0, arr)
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad(color="#263238")
        im = ax.imshow(masked, cmap=cmap_obj, vmin=vmin, vmax=vmax, extent=extent)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("X (m / grid)", fontsize=8)
    ax.set_ylabel("Y (m / grid)", fontsize=8)
    ax.tick_params(labelsize=7)
    if legend_note:
        ax.text(
            0.02,
            0.02,
            legend_note,
            transform=ax.transAxes,
            fontsize=7,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6, pad=2),
        )
    fig.tight_layout()
    return fig


def _api_get_json(base_url: str, path: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _api_get_bytes(base_url: str, path: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _api_post_json(base_url: str, path: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _run_remote_dashboard(api_url: str) -> None:
    """Separated-deployment mode: Streamlit frontend calling remote FastAPI backend."""
    with st.sidebar:
        try:
            health = _api_get_json(api_url, "/health", timeout=10.0)
            st.success(f"Backend connected ({health.get('status', 'ok')})")
        except Exception as exc:
            st.error(f"Cannot reach backend `{api_url}`: {exc}")
            return

        try:
            patches_resp = _api_get_json(api_url, "/patches?limit=500", timeout=20.0)
            patches = patches_resp.get("items", patches_resp.get("patches", []))
        except Exception as exc:
            st.error(f"Failed to list patches: {exc}")
            return

        if not patches:
            st.warning("Backend returned no patches.")
            return

        df_p = pd.DataFrame(patches)
        split = st.selectbox("Split", options=sorted(df_p["split"].unique().tolist()), index=0)
        split_df = df_p[df_p["split"] == split]
        patch_id = st.selectbox("Patch ID", options=split_df["patch_id"].astype(str).tolist())
        default_models = ["baseline_unet_b1_f100_s42", "hard_geometry_b3_f100_s42"]
        model_choice = st.selectbox("Model checkpoint", options=default_models + ["Custom..."], index=0)
        if model_choice == "Custom...":
            model_id = st.text_input("Custom Model ID", value=os.getenv("SHADOWSENSE_DEFAULT_MODEL", "baseline_unet_b1_f100_s42"))
        else:
            model_id = model_choice
        include_eval = st.checkbox("Include evaluation metrics (if labels exist)", value=True)
        run_btn = st.button("Run Inference", type="primary", use_container_width=True)

    patch_row = split_df[split_df["patch_id"].astype(str) == patch_id].iloc[0]
    az_str = "missing" if pd.isna(patch_row.get("sun_azimuth")) else f"{float(patch_row['sun_azimuth']):.1f}°"
    zen_str = "missing" if pd.isna(patch_row.get("sun_zenith")) else f"{float(patch_row['sun_zenith']):.1f}°"
    st.markdown(f"**SHADOWSENSE (Remote API)** / Patch: `{patch_id}` / Model: `{model_id}` / Solar Azimuth: `{az_str}`, Zenith: `{zen_str}`")

    if not run_btn and "last_remote_inference" not in st.session_state:
        st.info("Select a patch and click **Run Inference** to query the FastAPI backend.")
        return

    if run_btn:
        with st.spinner("Running remote inference on FastAPI backend..."):
            try:
                res = _api_post_json(
                    api_url,
                    "/predict",
                    {"patch_id": patch_id, "model_id": model_id, "include_eval": include_eval},
                )
                mask_bytes = _api_get_bytes(api_url, f"/artifacts/{res['mask_artifact']}")
                prob_bytes = _api_get_bytes(api_url, f"/artifacts/{res['probability_artifact']}")
                with MemoryFile(mask_bytes) as mf:
                    with mf.open() as src:
                        pred_mask = src.read(1)
                        b = src.bounds
                        extent = (b.left, b.right, b.bottom, b.top)
                with MemoryFile(prob_bytes) as pf:
                    with pf.open() as src:
                        shadow_prob = src.read(1)
                st.session_state["last_remote_inference"] = (res, pred_mask, shadow_prob, mask_bytes, prob_bytes, extent)
            except urllib.error.HTTPError as exc:
                st.error(f"Backend HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}")
                return
            except Exception as exc:
                st.error(f"Remote inference failed: {exc}")
                return

    res, pred_mask, shadow_prob, mask_bytes, prob_bytes, extent = st.session_state["last_remote_inference"]
    if res.get("geometry_status") in {"spectral_fallback", "spectral_only"}:
        st.warning(f"Geometry unavailable / spectral-only mode: {res.get('geometry_reason')}")
    else:
        st.success(f"Complete ({res.get('run_id')}): {res.get('geometry_reason')}")
    if res.get("partial_context") and res.get("partial_context_warning"):
        st.warning(f"Partial context: {res['partial_context_warning']}")

    legend_str = "0:Clear(Green) 1:Thick(White) 2:Thin(Cyan) 3:Shadow(Purple) 255:Nodata(Dark)"
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(_plot_raster(pred_mask, "Predicted Segmentation Mask", extent=extent, is_categorical=True, legend_note=legend_str))
    with col2:
        st.pyplot(_plot_raster(shadow_prob, "Shadow Model Score (Uncalibrated)", extent=extent, cmap="plasma"))

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    ev = res.get("eval_metrics") or {}
    m1.metric("Shadow IoU", f"{ev['shadow_iou']:.3f}" if "shadow_iou" in ev else "N/A")
    m2.metric("Precision / Recall", f"{ev['shadow_precision']:.2f} / {ev['shadow_recall']:.2f}" if "shadow_precision" in ev else "N/A")
    cwr = ev.get("clear_water_retention")
    m3.metric("Clear-Water Retention", f"{cwr:.1%}" if cwr is not None else "N/A")
    m4.metric("Context Support", f"{res.get('context_coverage', 0.0):.1%}")
    m5.metric("Valid Pixels", f"{res.get('valid_pixels', 0):,}")

    exp1, exp2, exp3 = st.columns(3)
    with exp1:
        st.download_button("Export Predicted Mask (GeoTIFF)", data=mask_bytes, file_name=f"{res['mask_artifact']}.tif", mime="image/tiff")
    with exp2:
        st.download_button("Export Shadow Score (GeoTIFF)", data=prob_bytes, file_name=f"{res['probability_artifact']}.tif", mime="image/tiff")
    with exp3:
        st.download_button("Export Run Metadata (JSON)", data=json.dumps(res, indent=2), file_name=f"meta-{res['run_id']}.json", mime="application/json")


def main() -> None:
    st.title("SHADOWSENSE AI")
    st.caption("Physics-guided, label-efficient Sentinel-2 cloud shadow segmentation")

    default_api = os.getenv("SHADOWSENSE_API_URL", "").strip()
    if not default_api:
        try:
            default_api = str(st.secrets.get("SHADOWSENSE_API_URL", "")).strip()
        except Exception:
            default_api = ""
    with st.sidebar:
        st.header("Configuration")
        api_url = st.text_input("Backend API URL (optional)", value=default_api, help="Set to FastAPI URL (e.g. Render backend URL) for separated deployment; leave empty for local mode.").strip()

    if api_url:
        _run_remote_dashboard(api_url)
        return

    try:
        from shadowsense.data.registry import load_manifest
        from shadowsense.inference import run_patch_inference
    except ImportError:
        st.info(
            "Running in remote frontend mode. Enter your deployed FastAPI **Backend API URL** "
            "(e.g. `https://<your-render-service>.onrender.com`) in the sidebar or set "
            "`SHADOWSENSE_API_URL` in Streamlit Secrets."
        )
        return

    with st.sidebar:
        manifest_path = Path(st.text_input("Manifest path", value="manifests/smoke_manifest.parquet"))
        models_dir = Path(st.text_input("Runs directory", value="artifacts/runs"))
        artifacts_dir = Path(st.text_input("Artifacts directory", value="artifacts"))

        if not manifest_path.exists():
            st.error(f"Manifest not found: `{manifest_path}`")
            return

        df = load_manifest(manifest_path, verify=False)
        split = st.selectbox("Split", options=sorted(df["split"].unique().tolist()), index=0)
        split_df = df[df["split"] == split]
        patch_id = st.selectbox("Patch ID", options=split_df["patch_id"].astype(str).tolist())

        ckpts = sorted(models_dir.rglob("best.pt")) if models_dir.exists() else []
        if not ckpts:
            st.warning(f"No trained checkpoints (`best.pt`) found under `{models_dir}`.")
            return

        ckpt_map = {p.parent.name: p for p in ckpts}
        model_id = st.selectbox("Model checkpoint", options=list(ckpt_map.keys()))
        run_btn = st.button("Run Inference", type="primary", use_container_width=True)

    patch_row = split_df[split_df["patch_id"].astype(str) == patch_id].iloc[0]
    az_str = "missing" if pd.isna(patch_row.get("sun_azimuth")) else f"{float(patch_row['sun_azimuth']):.1f}°"
    zen_str = "missing" if pd.isna(patch_row.get("sun_zenith")) else f"{float(patch_row['sun_zenith']):.1f}°"

    st.markdown(
        f"**SHADOWSENSE** / Patch: `{patch_id}` / Model: `{model_id}` / "
        f"Solar Azimuth: `{az_str}`, Zenith: `{zen_str}`"
    )

    if not run_btn and "last_inference" not in st.session_state:
        st.info("Select a patch and checkpoint, then click **Run Inference**.")
        return

    if run_btn:
        with st.spinner("Loading Sentinel-2 patch and running physics-guided inference..."):
            try:
                result, arrays = run_patch_inference(
                    patch_row=patch_row,
                    checkpoint_path=ckpt_map[model_id],
                    model_id=model_id,
                    artifacts_dir=artifacts_dir,
                    include_eval=True,
                )
                st.session_state["last_inference"] = (result, arrays)
            except Exception as exc:
                st.session_state.pop("last_inference", None)
                st.error(f"Failure state: {exc}. Retry with a valid checkpoint and patch.")
                return

    result, arrays = st.session_state["last_inference"]
    if result.patch_id != patch_id or result.model_id != model_id:
        st.warning("Displayed result is from a previous selection. Click **Run Inference** to update.")

    # Explicit UI state banners (§8)
    if result.geometry_status in {"spectral_fallback", "spectral_only"}:
        st.warning(f"Geometry unavailable / spectral-only mode: {result.geometry_reason}")
    else:
        st.success(f"Complete ({result.run_id}): {result.geometry_reason}")

    if result.partial_context and result.partial_context_warning:
        st.warning(f"Partial context: {result.partial_context_warning}")

    # Geospatial extent
    tf_raw = json.loads(patch_row["transform"]) if isinstance(patch_row["transform"], str) else patch_row["transform"]
    H, W = arrays["pred_mask"].shape
    x0, y0 = float(tf_raw[2]), float(tf_raw[5])
    x1, y1 = x0 + float(tf_raw[0]) * W, y0 + float(tf_raw[4]) * H
    extent = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))

    legend_str = "0:Clear(Green) 1:Thick(White) 2:Thin(Cyan) 3:Shadow(Purple) 255:Nodata(Dark)"

    # Row 1: RGB preview | Predicted mask (§8 layout)
    col1, col2 = st.columns(2)
    with col1:
        rgb = _rgb_preview(arrays["image"], arrays["valid_mask"])
        st.pyplot(_plot_raster(rgb, "RGB Preview (B04/B03/B02)", extent=extent))
    with col2:
        st.pyplot(
            _plot_raster(
                arrays["pred_mask"],
                "Predicted Segmentation Mask",
                extent=extent,
                is_categorical=True,
                legend_note=legend_str,
            )
        )

    # Row 2: Geometry prior | Spatial support (source coverage) | Shadow score
    col3, col4, col_sup = st.columns(3)
    with col3:
        st.pyplot(
            _plot_raster(
                arrays["prior"],
                "Geometry Candidate Prior",
                extent=extent,
                cmap="magma",
            )
        )
    with col_sup:
        sup = arrays.get("support", np.zeros_like(arrays["prior"]))
        st.pyplot(
            _plot_raster(
                sup,
                "In-Bounds Spatial Support (0 = Fallback)",
                extent=extent,
                cmap="cividis",
                legend_note=f"Mean={result.context_coverage:.1%} | Zero={result.zero_support_fraction:.1%}",
            )
        )
    with col4:
        st.pyplot(
            _plot_raster(
                arrays["shadow_prob"],
                "Shadow Model Score (Uncalibrated)",
                extent=extent,
                cmap="plasma",
            )
        )

    # Row 3: Reference mask (evaluation only) / error map
    if "label" in arrays:
        col5, col6 = st.columns(2)
        with col5:
            st.pyplot(
                _plot_raster(
                    arrays["label"],
                    "Reference Mask (Evaluation Only)",
                    extent=extent,
                    is_categorical=True,
                    legend_note=legend_str,
                )
            )
        with col6:
            lbl = arrays["label"]
            pred = arrays["pred_mask"]
            valid = lbl != IGNORE
            # 0=correct, 1=FP shadow, 2=FN shadow, 3=other mismatch
            err = np.full(lbl.shape, -1.0, dtype=np.float32)
            err[valid] = 0.0
            err[valid & (pred != lbl)] = 0.4
            err[valid & (pred == SHADOW) & (lbl != SHADOW)] = 0.75
            err[valid & (pred != SHADOW) & (lbl == SHADOW)] = 1.0
            st.pyplot(
                _plot_raster(
                    err,
                    "Shadow Error Map (0=OK, 0.75=FP, 1.0=FN)",
                    extent=extent,
                    cmap="coolwarm",
                )
            )

    # Footer: Metrics & Export links (§8)
    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    ev = result.eval_metrics or {}
    m1.metric("Shadow IoU", f"{ev['shadow_iou']:.3f}" if "shadow_iou" in ev else "N/A")
    m2.metric("Precision / Recall", f"{ev['shadow_precision']:.2f} / {ev['shadow_recall']:.2f}" if "shadow_precision" in ev else "N/A")
    cwr = ev.get("clear_water_retention")
    m3.metric("Clear-Water Retention", f"{cwr:.1%}" if cwr is not None else "N/A")
    m4.metric("Context Support", f"{result.context_coverage:.1%}")
    m5.metric("Valid Pixels", f"{result.valid_pixels:,}")

    exp1, exp2, exp3 = st.columns(3)
    with exp1:
        st.download_button(
            "Export Predicted Mask (GeoTIFF)",
            data=Path(result.mask_path).read_bytes(),
            file_name=Path(result.mask_path).name,
            mime="image/tiff",
        )
    with exp2:
        st.download_button(
            "Export Shadow Score (GeoTIFF)",
            data=Path(result.probability_path).read_bytes(),
            file_name=Path(result.probability_path).name,
            mime="image/tiff",
        )
    with exp3:
        st.download_button(
            "Export Run Metadata (JSON)",
            data=Path(result.metadata_path).read_bytes(),
            file_name=Path(result.metadata_path).name,
            mime="application/json",
        )


if __name__ == "__main__":
    main()
