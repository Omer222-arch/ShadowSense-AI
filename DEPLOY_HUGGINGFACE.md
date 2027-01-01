# Deploying ShadowSense AI on Hugging Face Spaces (Separated Frontend & Backend)

ShadowSense AI supports deploying the **FastAPI backend** ([`api/app.py`](api/app.py)) and **Streamlit frontend** ([`dashboard/app.py`](dashboard/app.py)) as two separate Hugging Face Spaces.

---

## 1. Backend Space (FastAPI + PyTorch + Rasterio)

1. Create a new Hugging Face Space:
   - **SDK:** `Docker`
   - **Hardware:** `CPU basic` (2 vCPU, 16 GB RAM — free tier)
2. Push this repository (including [`Dockerfile`](Dockerfile) and [`.dockerignore`](.dockerignore)).
3. The container exposes port **`7860`** and runs:
   ```bash
   uvicorn api.app:app --host 0.0.0.0 --port 7860
   ```
4. *(Optional)* Upload or mount your trained `best.pt` checkpoints under `artifacts/runs/<model_id>/best.pt` and your manifest/rasters, or set Space environment variables:
   - `SHADOWSENSE_MANIFEST` (default: `manifests/smoke_manifest.parquet`)
   - `SHADOWSENSE_RUNS_DIR` (default: `artifacts/runs`)
   - `SHADOWSENSE_ARTIFACTS_DIR` (default: `artifacts`)
   - `SHADOWSENSE_CORS_ORIGINS` (default: `*`)
5. Verify the backend is live at `https://<your-user>-<backend-space>.hf.space/health`.

---

## 2. Frontend Space (Streamlit Dashboard)

1. Create a second Hugging Face Space:
   - **SDK:** `Streamlit`
   - **App file:** `dashboard/app.py` (set `app_file: dashboard/app.py` in the Space `README.md` frontmatter)
2. In the Frontend Space **Settings → Variables and secrets**, add:
   - `SHADOWSENSE_API_URL` = `https://<your-user>-<backend-space>.hf.space`
3. When `SHADOWSENSE_API_URL` is set, [`dashboard/app.py`](dashboard/app.py) automatically switches to **Remote API Mode**:
   - Lists patches via `GET /patches`
   - Runs inference via `POST /predict`
   - Fetches predicted mask & shadow score GeoTIFFs via `GET /artifacts/{artifact_id}`
   - Displays all status banners, metrics, and GeoTIFF/JSON download buttons.
