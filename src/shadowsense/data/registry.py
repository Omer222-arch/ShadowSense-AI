"""Dataset manifest, ROI-grouped splitting, and SQLite metadata registry (§5, §5.1)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "patch_id",
    "roi_id",
    "split",
    "image_uri",
    "label_uri",
    "crs",
    "transform",
    "shape",
    "sun_azimuth",
    "sun_zenith",
    "sun_angle_valid",
    "sha256",
)
VALID_SPLITS = frozenset({"train", "val", "test"})
VALID_RUN_STATUSES = frozenset({"pending", "complete", "failed"})
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def is_valid_sha256_hex(digest: str) -> bool:
    """Verify a string is a 64-character lowercase hexadecimal SHA-256 digest."""
    if not isinstance(digest, str):
        return False
    return bool(_SHA256_HEX_RE.match(digest.lower()))


def compute_file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum of a file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dict_sha256(payload: Any) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_split_integrity(df: pd.DataFrame, require_acquisition_id: bool = False) -> None:
    """Enforce split invariants: unique patch_id, valid splits, and no ROI/acquisition overlap."""
    missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    if require_acquisition_id:
        if "acquisition_id" not in df.columns:
            raise ValueError("Manifest missing required 'acquisition_id' column.")
        if df["acquisition_id"].isna().any() or (df["acquisition_id"].astype(str).str.strip() == "").any():
            raise ValueError("Manifest contains null or empty 'acquisition_id' entries.")

    if df["patch_id"].duplicated().any():
        dups = df.loc[df["patch_id"].duplicated(), "patch_id"].tolist()
        raise ValueError(f"Duplicate patch_id entries found: {dups[:5]}")

    bad_splits = set(df["split"].unique()) - VALID_SPLITS
    if bad_splits:
        raise ValueError(f"Invalid split labels {sorted(bad_splits)}; allowed: {sorted(VALID_SPLITS)}")

    for idx, digest in enumerate(df["sha256"]):
        if not is_valid_sha256_hex(str(digest)):
            raise ValueError(f"Malformed sha256 at row {idx}: {digest!r}")

    roi_splits = df.groupby("roi_id")["split"].nunique()
    leaking_rois = roi_splits[roi_splits > 1].index.tolist()
    if leaking_rois:
        raise ValueError(f"ROI leakage across splits detected for roi_id(s): {leaking_rois}")

    if "acquisition_id" in df.columns:
        non_null_acq = df.dropna(subset=["acquisition_id"])
        if not non_null_acq.empty:
            acq_splits = non_null_acq.groupby("acquisition_id")["split"].nunique()
            leaking_acqs = acq_splits[acq_splits > 1].index.tolist()
            if leaking_acqs:
                raise ValueError(
                    f"Acquisition leakage across splits detected for acquisition_id(s): {leaking_acqs}"
                )

    sha_norm = df["sha256"].astype(str).str.lower()
    sha_splits = df.assign(_sha_norm=sha_norm).groupby("_sha_norm")["split"].nunique()
    leaking_shas = sha_splits[sha_splits > 1].index.tolist()
    if leaking_shas:
        raise ValueError(
            f"Duplicate raster content (sha256) across splits detected: {leaking_shas[:5]}"
        )


def compute_manifest_digest(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 digest over sorted (patch_id, roi_id, split, sha256) rows."""
    records = sorted(
        (
            str(r.patch_id),
            str(r.roi_id),
            str(r.split),
            str(r.sha256).lower(),
        )
        for r in df.itertuples(index=False)
    )
    return compute_dict_sha256(records)


def get_git_revision(repo_root: str | Path = ".") -> str:
    """Return current git HEAD SHA if inside a git worktree, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def collect_run_provenance(
    manifest_path: Path | str,
    df: pd.DataFrame,
    transforms: Any = None,
    seed: int | None = None,
    sampling_seed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect audit provenance: code revision, manifest hash, transforms, and subset ROI IDs (P2)."""
    subset_ids = {
        str(split_name): sorted(sub["roi_id"].astype(str).unique().tolist())
        for split_name, sub in df.groupby("split")
    }
    prov: dict[str, Any] = {
        "code_revision": get_git_revision(),
        "manifest_path": str(manifest_path),
        "manifest_digest": compute_manifest_digest(df),
        "subset_ids": subset_ids,
        "transforms": transforms if transforms is not None else [],
        "seed": seed,
        "sampling_seed": sampling_seed,
    }
    if extra:
        prov.update(extra)
    return prov


def load_manifest(path: str | Path, verify: bool = True) -> pd.DataFrame:
    """Load dataset manifest from Parquet (or CSV) and optionally verify invariants."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")
    if p.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(p)
    elif p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        raise ValueError(f"Unsupported manifest format: {p.suffix}")

    if verify:
        verify_split_integrity(df)
    return df


def save_manifest(df: pd.DataFrame, path: str | Path, verify: bool = True) -> Path:
    """Save dataset manifest as Parquet (or CSV) after verifying invariants."""
    if verify:
        verify_split_integrity(df)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in {".parquet", ".pq"}:
        df.to_parquet(p, index=False)
    elif p.suffix.lower() == ".csv":
        df.to_csv(p, index=False)
    else:
        raise ValueError(f"Unsupported manifest format: {p.suffix}")
    return p


def nested_train_groups(
    df: pd.DataFrame,
    fraction: float,
    seed: int = 42,
) -> list[str]:
    """Return nested ROI-grouped training patch_ids for a given label fraction and seed.

    For a fixed seed, subsets are strictly nested by ROI group:
    10% subset is contained in 25%, which is contained in 50%, which is contained in 100%.
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"label_fraction must be in (0, 1], got {fraction}")

    train_df = df[df["split"] == "train"]
    if train_df.empty:
        raise ValueError("Manifest contains no training samples.")

    rois = sorted(train_df["roi_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(int(seed))
    permuted_rois = list(rng.permutation(rois))

    if fraction >= 1.0:
        selected_rois = set(permuted_rois)
    else:
        n_keep = max(1, int(np.ceil(len(permuted_rois) * fraction)))
        selected_rois = set(permuted_rois[:n_keep])

    subset = train_df[train_df["roi_id"].astype(str).isin(selected_rois)]
    return subset["patch_id"].astype(str).tolist()


class ExperimentRegistry:
    """Small SQLite metadata database enforcing ROI, patch, and run invariants (§5.1)."""

    SCHEMA_SQL = """
    PRAGMA foreign_keys = ON;
    CREATE TABLE IF NOT EXISTS roi (
        id TEXT PRIMARY KEY NOT NULL,
        split TEXT NOT NULL CHECK(split IN ('train','val','test'))
    );
    CREATE TABLE IF NOT EXISTS patch (
        id TEXT PRIMARY KEY NOT NULL,
        roi_id TEXT NOT NULL REFERENCES roi(id),
        image_uri TEXT NOT NULL,
        sha256 TEXT NOT NULL CHECK(length(sha256)=64)
    );
    CREATE TABLE IF NOT EXISTS run (
        id TEXT PRIMARY KEY NOT NULL,
        config_hash TEXT NOT NULL CHECK(length(config_hash)=64),
        model_hash TEXT NOT NULL CHECK(length(model_hash)=64),
        status TEXT NOT NULL CHECK(status IN ('pending','complete','failed')),
        manifest_hash TEXT DEFAULT '',
        artifact_uri TEXT DEFAULT ''
    );
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(self.SCHEMA_SQL)
            # Migrate older run tables lacking manifest_hash/artifact_uri columns
            cols = {row[1] for row in conn.execute("PRAGMA table_info(run)").fetchall()}
            if "manifest_hash" not in cols:
                conn.execute("ALTER TABLE run ADD COLUMN manifest_hash TEXT DEFAULT ''")
            if "artifact_uri" not in cols:
                conn.execute("ALTER TABLE run ADD COLUMN artifact_uri TEXT DEFAULT ''")

    def register_roi(self, roi_id: str, split: str) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r}")
        with self._connect() as conn:
            existing = conn.execute("SELECT split FROM roi WHERE id = ?", (roi_id,)).fetchone()
            if existing is not None:
                if existing[0] != split:
                    raise ValueError(
                        f"ROI {roi_id!r} already registered with split {existing[0]!r}, cannot assign {split!r}"
                    )
                return
            conn.execute("INSERT INTO roi (id, split) VALUES (?, ?)", (roi_id, split))

    def register_patch(self, patch_id: str, roi_id: str, image_uri: str, sha256: str) -> None:
        digest = str(sha256).lower()
        if not is_valid_sha256_hex(digest):
            raise ValueError(f"Malformed sha256 hex digest: {sha256!r}")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO patch (id, roi_id, image_uri, sha256) VALUES (?, ?, ?, ?)",
                (patch_id, roi_id, str(image_uri), digest),
            )

    def sync_manifest(self, df: pd.DataFrame) -> None:
        """Validate and register all ROIs and patches from a manifest dataframe."""
        verify_split_integrity(df)
        with self._connect() as conn:
            for roi_id, split in df[["roi_id", "split"]].drop_duplicates().itertuples(index=False):
                existing = conn.execute("SELECT split FROM roi WHERE id = ?", (roi_id,)).fetchone()
                if existing is None:
                    conn.execute("INSERT INTO roi (id, split) VALUES (?, ?)", (str(roi_id), str(split)))
                elif existing[0] != split:
                    raise ValueError(f"ROI {roi_id!r} split conflict: {existing[0]} vs {split}")

            for row in df.itertuples(index=False):
                digest = str(row.sha256).lower()
                if not is_valid_sha256_hex(digest):
                    raise ValueError(f"Malformed sha256 hex digest: {row.sha256!r}")
                existing_patch = conn.execute("SELECT sha256 FROM patch WHERE id = ?", (str(row.patch_id),)).fetchone()
                if existing_patch is None:
                    conn.execute(
                        "INSERT INTO patch (id, roi_id, image_uri, sha256) VALUES (?, ?, ?, ?)",
                        (str(row.patch_id), str(row.roi_id), str(row.image_uri), digest),
                    )
                elif existing_patch[0] != digest:
                    raise ValueError(f"Patch {row.patch_id!r} checksum mismatch with registry!")

    def record_run(
        self,
        run_id: str,
        config_hash: str,
        model_hash: str,
        status: str,
        manifest_hash: str = "",
        artifact_uri: str = "",
    ) -> None:
        if status not in VALID_RUN_STATUSES:
            raise ValueError(f"Invalid run status {status!r}")
        cfg_h = str(config_hash).lower()
        mdl_h = str(model_hash).lower()
        if not is_valid_sha256_hex(cfg_h):
            raise ValueError(f"Malformed config_hash SHA-256: {config_hash!r}")
        if not is_valid_sha256_hex(mdl_h):
            raise ValueError(f"Malformed model_hash SHA-256: {model_hash!r}")
        if manifest_hash and not is_valid_sha256_hex(str(manifest_hash).lower()):
            raise ValueError(f"Malformed manifest_hash SHA-256: {manifest_hash!r}")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run (id, config_hash, model_hash, status, manifest_hash, artifact_uri)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    config_hash=excluded.config_hash,
                    model_hash=excluded.model_hash,
                    status=excluded.status,
                    manifest_hash=excluded.manifest_hash,
                    artifact_uri=excluded.artifact_uri
                """,
                (run_id, cfg_h, mdl_h, status, str(manifest_hash).lower(), str(artifact_uri)),
            )

    def get_run(self, run_id: str) -> dict[str, str] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, config_hash, model_hash, status, manifest_hash, artifact_uri FROM run WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "config_hash": row[1],
            "model_hash": row[2],
            "status": row[3],
            "manifest_hash": row[4] or "",
            "artifact_uri": row[5] or "",
        }
