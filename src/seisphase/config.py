"""Konstanta dan konfigurasi proyek.

Semua path diturunkan dari PROJECT_DIR supaya notebook cukup mengatur satu variabel.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

SAMPLING_RATE = 100          # Hz, semua data diseragamkan ke 100 Hz
TRACE_LEN = 6000             # panjang trace STEAD (60 detik)
WINDOW = 3001                # panjang jendela model (30 detik), sama seperti PhaseNet
COMPONENTS = "ZNE"           # urutan kanal di seluruh proyek
PHASES = ("P", "S", "N")     # urutan kanal output model


def project_paths(project_dir: str | os.PathLike) -> dict:
    """Kembalikan dict berisi semua folder proyek dan buat foldernya bila belum ada."""
    root = Path(project_dir)
    paths = {
        "root": root,
        "data": root / "data",
        "raw": Path("/content/stead_raw"),      # disk lokal Colab (sementara, besar)
        "runs": root / "runs",
        "results": root / "results",
        "figures": root / "results" / "figures",
        "exports": root / "exports",
    }
    for k, p in paths.items():
        if k == "raw":
            continue
        p.mkdir(parents=True, exist_ok=True)
    return paths


@dataclass
class AugConfig:
    """Peluang tiap augmentasi (hanya dipakai saat training)."""
    p_shift_pad: float = 0.3      # geser P ke posisi mana pun dengan padding derau
    p_add_noise: float = 0.4      # tambah derau nyata (dari trace noise) atau Gaussian
    noise_scale: tuple = (0.05, 0.6)
    p_channel_drop: float = 0.15  # matikan 1–2 kanal
    p_gap: float = 0.1            # sisipkan gap (nilai nol) yang tidak menutupi P/S
    gap_len: tuple = (50, 500)
    p_flip: float = 0.5           # balik polaritas semua kanal
    margin: int = 100             # jarak minimum P dari tepi jendela (sampel)


@dataclass
class TrainConfig:
    run_name: str = "phasenet_v1"
    model: str = "phasenet"               # "phasenet" | "phasenet_attn"
    filters: tuple = (8, 16, 32, 64, 128)
    kernel: int = 7
    stride: int = 4
    dropout: float = 0.1
    attn_layers: int = 2
    attn_heads: int = 4
    window: int = WINDOW
    sigma: float = 20.0                    # lebar label Gaussian (sampel); 20 = 0,2 s
    norm: str = "std"                      # "std" | "peak"
    loss: str = "ce"                       # "ce" | "focal" | "ce_weighted"
    class_weights: tuple = (1.0, 1.0, 1.0)
    focal_gamma: float = 2.0
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    patience: int = 6
    num_workers: int = 2
    amp: bool = True
    seed: int = 42
    augment: bool = True
    aug: AugConfig = field(default_factory=AugConfig)
    max_train_samples: int | None = None   # batasi data latih (untuk ablasi cepat)
    max_dev_samples: int | None = 5000
    eval_threshold: float = 0.5
    tol_s: float = 0.5                     # toleransi pick benar (detik)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d)
        aug = AugConfig(**d.pop("aug", {}))
        for k in ("filters", "class_weights"):
            if k in d and isinstance(d[k], list):
                d[k] = tuple(d[k])
        for k in ("noise_scale", "gap_len"):
            v = getattr(aug, k)
            if isinstance(v, list):
                setattr(aug, k, tuple(v))
        return cls(aug=aug, **d)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "TrainConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
