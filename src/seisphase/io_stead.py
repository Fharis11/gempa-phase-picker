"""Membaca STEAD asli (chunk HDF5 + CSV), memilih subset, dan menyimpan subset ringkas.

Format STEAD asli (github.com/smousavi05/STEAD):
    - file CSV metadata, satu baris per trace (kolom trace_name, p_arrival_sample, ...)
    - file HDF5 dengan dataset  data/<trace_name>  berbentuk (6000, 3), urutan kanal E, N, Z

Format subset ringkas proyek ini (disimpan di Google Drive):
    - <nama>.h5   : dataset "waveforms" (N, 3, 6000) float16 ZNE yang sudah dibagi skala,
                    dataset "scale" (N,) float32 (amplitudo maksimum asli per trace)
    - <nama>_meta.csv : metadata dengan kolom kanonik, baris ke-i = waveforms[i]
"""
from __future__ import annotations

import os
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

STEAD_CHUNK_URLS = {
    "chunk1": "https://rebrand.ly/chunk1",   # noise  (~14,6 GB zip)
    "chunk2": "https://rebrand.ly/chunk2",   # gempa lokal (~13,7 GB zip)
    "chunk3": "https://rebrand.ly/chunk3",
    "chunk4": "https://rebrand.ly/chunk4",
    "chunk5": "https://rebrand.ly/chunk5",
    "chunk6": "https://rebrand.ly/chunk6",
}

# Nama kolom kanonik yang dipakai seluruh proyek
CANONICAL = [
    "trace_name", "trace_category", "network_code", "receiver_code",
    "receiver_latitude", "receiver_longitude",
    "p_arrival_sample", "s_arrival_sample", "p_status", "s_status",
    "source_id", "source_magnitude", "source_magnitude_type",
    "source_latitude", "source_longitude", "source_depth_km",
    "source_distance_km", "snr_db", "trace_start_time", "chunk",
]

# Alias dari nama kolom SeisBench / dataset lain ke nama kanonik
ALIASES = {
    "trace_p_arrival_sample": "p_arrival_sample",
    "trace_P_arrival_sample": "p_arrival_sample",
    "trace_s_arrival_sample": "s_arrival_sample",
    "trace_S_arrival_sample": "s_arrival_sample",
    "path_ep_distance_km": "source_distance_km",
    "trace_snr_db": "snr_db",
    "station_code": "receiver_code",
    "station_network_code": "network_code",
    "station_latitude_deg": "receiver_latitude",
    "station_longitude_deg": "receiver_longitude",
    "source_latitude_deg": "source_latitude",
    "source_longitude_deg": "source_longitude",
    "trace_p_status": "p_status",
    "trace_s_status": "s_status",
}

P_COL_PATTERN = re.compile(r"^trace_(p|P|Pg|Pn|P1|pP)_arrival_sample$")
S_COL_PATTERN = re.compile(r"^trace_(s|S|Sg|Sn|S1)_arrival_sample$")


# ----------------------------------------------------------------------------- unduh

def download_chunk(name: str, dest_dir: str | os.PathLike, keep_zip: bool = False) -> Path:
    """Unduh satu chunk STEAD dan ekstrak. Mengembalikan folder hasil ekstrak.

    Tautan rebrand.ly mengarah ke hosting pihak ketiga; jika gagal (bukan file zip),
    fungsi ini berhenti dengan pesan yang menjelaskan alternatifnya.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out_dir = dest / name
    if out_dir.exists() and any(out_dir.glob("*.hdf5")) and any(out_dir.glob("*.csv")):
        print(f"[skip] {name} sudah ada di {out_dir}")
        return out_dir
    zip_path = dest / f"{name}.zip"
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        url = STEAD_CHUNK_URLS[name]
        print(f"Mengunduh {name} dari {url} (belasan GB, bisa 10–40 menit)...")
        subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", str(zip_path), url], check=False)
    if not zipfile.is_zipfile(zip_path):
        size = zip_path.stat().st_size if zip_path.exists() else 0
        raise RuntimeError(
            f"{zip_path} bukan file zip yang valid (ukuran {size/1e6:.1f} MB). "
            "Kemungkinan tautan rebrand.ly berubah atau hosting membatasi unduhan. "
            "Alternatif: (1) buka https://github.com/smousavi05/STEAD untuk tautan terbaru, "
            "(2) pakai jalur SeisBench di notebook 01 (opsi B)."
        )
    print("Mengekstrak...")
    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    # file kadang berada di subfolder; pindahkan ke out_dir
    for f in list(out_dir.rglob("*.hdf5")) + list(out_dir.rglob("*.csv")):
        if f.parent != out_dir:
            f.rename(out_dir / f.name)
    if not keep_zip:
        zip_path.unlink()
    print(f"Selesai: {sorted(p.name for p in out_dir.iterdir())}")
    return out_dir


def find_chunk_files(chunk_dir: str | os.PathLike) -> tuple[Path, Path]:
    d = Path(chunk_dir)
    h5 = sorted(d.glob("*.hdf5"))
    csv = sorted(d.glob("*.csv"))
    if not h5 or not csv:
        raise FileNotFoundError(f"hdf5/csv tidak ditemukan di {d}")
    return h5[0], csv[0]


# ----------------------------------------------------------------------------- metadata

def parse_snr(v) -> float:
    """SNR STEAD berbentuk string '[56.8 55.4 47.4]' (per kanal). Ambil rata-rata."""
    if v is None:
        return np.nan
    if isinstance(v, (int, float, np.floating)):
        return float(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = np.asarray(v, dtype=float)
        return float(np.nanmean(arr)) if arr.size else np.nan
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(v))
    if not nums:
        return np.nan
    return float(np.mean([float(x) for x in nums]))


def normalize_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Samakan nama kolom ke bentuk kanonik dan tambahkan kolom turunan."""
    df = df.copy()
    rename = {k: v for k, v in ALIASES.items() if k in df.columns and v not in df.columns}
    df = df.rename(columns=rename)
    if "p_arrival_sample" not in df.columns:
        cands = [c for c in df.columns if P_COL_PATTERN.match(c)]
        if cands:
            df["p_arrival_sample"] = df[cands].bfill(axis=1).iloc[:, 0]
    if "s_arrival_sample" not in df.columns:
        cands = [c for c in df.columns if S_COL_PATTERN.match(c)]
        if cands:
            df["s_arrival_sample"] = df[cands].bfill(axis=1).iloc[:, 0]
    for c in ("p_arrival_sample", "s_arrival_sample", "source_magnitude",
              "source_distance_km", "source_depth_km"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "snr_db" in df.columns:
        df["snr_db"] = df["snr_db"].map(parse_snr)
    if "trace_category" not in df.columns:
        df["trace_category"] = np.where(df["p_arrival_sample"].notna(), "earthquake_local", "noise")
    df["is_noise"] = df["trace_category"].astype(str).str.contains("noise")
    if "s_arrival_sample" in df.columns and "p_arrival_sample" in df.columns:
        df["sp_time_s"] = (df["s_arrival_sample"] - df["p_arrival_sample"]) / 100.0
    if "source_id" in df.columns:
        sid = df["source_id"].astype(str)
        bad = sid.isin(["None", "nan", "NaN", ""]) | df["source_id"].isna()
        # trace noise tidak punya event: jadikan grup sendiri supaya split tetap valid
        df["source_id"] = np.where(bad, "noise_" + df["trace_name"].astype(str), sid)
    return df


def load_stead_csv(csv_path: str | os.PathLike, chunk_name: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df = normalize_metadata(df)
    if chunk_name is not None:
        df["chunk"] = chunk_name
    return df


def quality_flags(df: pd.DataFrame, trace_len: int = 6000) -> pd.DataFrame:
    """Tandai baris gempa yang janggal (label hilang, di luar trace, S sebelum P)."""
    eq = ~df["is_noise"]
    p = df["p_arrival_sample"]
    s = df["s_arrival_sample"]
    flags = pd.DataFrame(index=df.index)
    flags["p_missing"] = eq & p.isna()
    flags["s_missing"] = eq & s.isna()
    flags["p_out_of_trace"] = eq & ((p < 0) | (p >= trace_len))
    flags["s_out_of_trace"] = eq & ((s < 0) | (s >= trace_len))
    flags["s_before_p"] = eq & (s <= p)
    flags["any_bad"] = flags.any(axis=1)
    return flags


def select_subset(df_eq: pd.DataFrame, df_noise: pd.DataFrame | None, n_eq: int, n_noise: int,
                  seed: int = 42, min_snr_db: float | None = None) -> pd.DataFrame:
    """Ambil subset acak (reproducible). Event dengan label rusak dibuang dulu."""
    rng = np.random.default_rng(seed)
    eq = df_eq[~df_eq["is_noise"]].copy()
    eq = eq[~quality_flags(eq)["any_bad"]]
    if min_snr_db is not None:
        eq = eq[eq["snr_db"] >= min_snr_db]
    n_eq = min(n_eq, len(eq))
    eq = eq.iloc[rng.choice(len(eq), n_eq, replace=False)]
    parts = [eq]
    if df_noise is not None and n_noise > 0:
        nz = df_noise[df_noise["is_noise"]]
        n_noise = min(n_noise, len(nz))
        parts.append(nz.iloc[rng.choice(len(nz), n_noise, replace=False)])
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------- ekspor subset

def _stead_to_zne(arr: np.ndarray) -> np.ndarray:
    """(6000, 3) E,N,Z  ->  (3, 6000) Z,N,E"""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"bentuk tak terduga {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[1] != 3:
        arr = arr.T
    return arr.T[[2, 1, 0]]


def _scale_to_f16(w: np.ndarray) -> tuple[np.ndarray, float]:
    w = w - w.mean(axis=-1, keepdims=True)
    s = float(np.max(np.abs(w)))
    if not np.isfinite(s) or s == 0:
        s = 1.0
    return (w / s).astype(np.float16), s


def export_subset(df_subset: pd.DataFrame, chunk_h5: dict, out_h5: str | os.PathLike,
                  out_csv: str | os.PathLike, trace_len: int = 6000) -> None:
    """Salin waveform subset dari HDF5 STEAD asli ke file ringkas.

    chunk_h5: dict nama_chunk -> path HDF5 asli. df_subset wajib punya kolom 'chunk'.
    """
    import h5py
    from tqdm.auto import tqdm

    n = len(df_subset)
    out_h5 = Path(out_h5)
    tmp = out_h5.with_suffix(".tmp.h5")
    handles = {k: h5py.File(v, "r") for k, v in chunk_h5.items()}
    try:
        with h5py.File(tmp, "w") as fo:
            dw = fo.create_dataset("waveforms", (n, 3, trace_len), dtype="float16",
                                   chunks=(1, 3, trace_len))
            ds = fo.create_dataset("scale", (n,), dtype="float32")
            for i, row in enumerate(tqdm(df_subset.itertuples(index=False), total=n)):
                arr = handles[row.chunk]["data"][row.trace_name][()]
                w = _stead_to_zne(arr)[:, :trace_len]
                if w.shape[1] < trace_len:
                    w = np.pad(w, ((0, 0), (0, trace_len - w.shape[1])))
                dw[i], ds[i] = _scale_to_f16(w)
    finally:
        for h in handles.values():
            h.close()
    tmp.replace(out_h5)
    df_subset.to_csv(out_csv, index=False)
    print(f"Tersimpan {n} trace -> {out_h5} ({out_h5.stat().st_size/1e9:.2f} GB)")


def export_from_seisbench(dataset, indices, out_h5, out_csv, trace_len: int = 6000) -> None:
    """Jalur alternatif: ekspor subset dari objek seisbench.data.WaveformDataset."""
    import h5py
    from tqdm.auto import tqdm

    meta = normalize_metadata(dataset.metadata.iloc[indices].reset_index(drop=True))
    n = len(meta)
    with h5py.File(out_h5, "w") as fo:
        dw = fo.create_dataset("waveforms", (n, 3, trace_len), dtype="float16", chunks=(1, 3, trace_len))
        ds = fo.create_dataset("scale", (n,), dtype="float32")
        for j, idx in enumerate(tqdm(indices)):
            w = np.asarray(dataset.get_waveforms(int(idx)), dtype=np.float32)
            if w.shape[0] != 3 and w.shape[-1] == 3:
                w = w.T
            w = w[:, :trace_len]
            if w.shape[1] < trace_len:
                w = np.pad(w, ((0, 0), (0, trace_len - w.shape[1])))
            dw[j], ds[j] = _scale_to_f16(np.nan_to_num(w))
    meta["chunk"] = "seisbench"
    meta.to_csv(out_csv, index=False)


# ----------------------------------------------------------------------------- muat subset

def load_subset(h5_path: str | os.PathLike, csv_path: str | os.PathLike, to_ram: bool = True):
    """Muat subset ringkas. to_ram=True memuat seluruh waveform (float16) ke RAM."""
    import h5py

    meta = pd.read_csv(csv_path, low_memory=False)
    if "is_noise" not in meta.columns:
        meta = normalize_metadata(meta)
    f = h5py.File(h5_path, "r")
    if to_ram:
        waves = f["waveforms"][()]
        scale = f["scale"][()]
        f.close()
    else:
        waves, scale = f["waveforms"], f["scale"]
    if len(meta) != waves.shape[0]:
        raise ValueError("jumlah baris metadata tidak sama dengan jumlah waveform")
    return waves, scale, meta
