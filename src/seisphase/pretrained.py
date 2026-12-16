"""Model pretrained SeisBench (PhaseNet, EQTransformer) sebagai pembanding.

PENTING: bobot pretrained "stead" dilatih dengan split STEAD versi SeisBench, yang
BERBEDA dari split proyek ini. Sebagian event test kita mungkin pernah dilihat model
pretrained, jadi skornya di STEAD cenderung terlalu optimistis. Perbandingan yang adil
adalah di dataset lain (Iquique, notebook 06) dan data Indonesia (notebook 08).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .evaluation import _row, attach_meta


def load_pretrained(name: str = "PhaseNet", weights: str = "stead", device=None):
    import seisbench.models as sbm
    import torch

    cls = {"PhaseNet": sbm.PhaseNet, "EQTransformer": sbm.EQTransformer}[name]
    model = cls.from_pretrained(weights)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval()


def to_stream(x: np.ndarray, sr: float = 100.0, net: str = "XX", sta: str = "SYN"):
    from obspy import Stream, Trace, UTCDateTime

    return Stream([Trace(data=np.ascontiguousarray(x[c], dtype=np.float32),
                         header={"network": net, "station": sta, "channel": f"HH{comp}",
                                 "sampling_rate": sr, "starttime": UTCDateTime(0)})
                   for c, comp in enumerate("ZNE")])


def annotate_probs(model, x: np.ndarray, sr: float = 100.0) -> dict:
    """Jalankan model.annotate dan kembalikan kurva P/S yang sejajar dengan input."""
    from obspy import UTCDateTime

    st = to_stream(x, sr)
    ann = model.annotate(st)
    L = x.shape[1]
    out = {}
    for ph in ("P", "S"):
        sel = ann.select(channel=f"*_{ph}")
        curve = np.zeros(L, dtype=np.float32)
        if len(sel):
            tr = sel[0]
            off = int(round((tr.stats.starttime - UTCDateTime(0)) * sr))
            data = np.asarray(tr.data, dtype=np.float32)
            if tr.stats.sampling_rate != sr:
                t_src = np.arange(len(data)) / tr.stats.sampling_rate
                data = np.interp(np.arange(L) / sr - off / sr, t_src, data, left=0, right=0)
                off = 0
            a, b = max(off, 0), min(off + len(data), L)
            if b > a:
                curve[a:b] = data[a - off:b - off]
        out[ph] = curve
    return out


def pretrained_trace_predictions(model, waves, meta, indices, sr: float = 100.0) -> pd.DataFrame:
    rows = []
    for i in tqdm(indices, desc=type(model).__name__):
        pr = annotate_probs(model, np.asarray(waves[i], dtype=np.float32), sr)
        rows.append(_row(i, meta, pr["P"].argmax(), pr["P"].max(), pr["S"].argmax(), pr["S"].max()))
    return attach_meta(pd.DataFrame(rows), meta)
