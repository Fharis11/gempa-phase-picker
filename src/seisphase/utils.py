"""Utilitas kecil: seed, simpan JSON, registri eksperimen."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _to_jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    raise TypeError(f"tidak bisa diubah ke JSON: {type(o)}")


def save_json(obj, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=_to_jsonable))


def load_json(path: str | os.PathLike):
    return json.loads(Path(path).read_text())


def append_registry(results_dir: str | os.PathLike, row: dict) -> None:
    """Tambahkan satu baris ringkasan eksperimen ke results/registry.csv."""
    import pandas as pd

    path = Path(results_dir) / "registry.csv"
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **row}
    df_new = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(path, index=False)


def copy_to_local(path: str | os.PathLike, dst_dir: str = "/content/cache") -> Path:
    """Salin file dari Google Drive ke disk lokal Colab (baca jauh lebih cepat).

    Dilewati bila salinan dengan ukuran sama sudah ada.
    """
    import shutil

    src = Path(path)
    dst = Path(dst_dir) / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        print(f"Menyalin {src.name} ({src.stat().st_size/1e9:.2f} GB) ke disk lokal...")
        shutil.copy(src, dst)
    return dst


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self.t0
