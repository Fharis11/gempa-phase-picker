"""Mengambil data seismik nyata lewat layanan FDSN (ObsPy) dan waktu tiba teoretis (TauP).

Dipakai di notebook 07 (sinyal kontinu) dan 08 (data Indonesia).
"""
from __future__ import annotations

import numpy as np

COMP_MAP = {"Z": "Z", "N": "N", "E": "E", "1": "N", "2": "E"}


def get_client(name: str):
    """Client FDSN. Untuk GEOFON, ObsPy memakai kunci 'GFZ' (versi lama: 'GEOFON')."""
    from obspy.clients.fdsn import Client

    candidates = [name] + (["GFZ", "GEOFON"] if name.upper() in ("GFZ", "GEOFON") else [])
    last = None
    for c in candidates:
        try:
            return Client(c, timeout=60)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def stream_to_zne(st, sr: float = 100.0):
    """ObsPy Stream (3 komponen) -> (array (3, L) ZNE, starttime). None bila komponen tidak lengkap.

    Gabung gap (isi 0), pilih satu location code, demean, resample ke `sr`
    (dengan lowpass anti-alias bila downsampling). Komponen 1/2 dipetakan ke N/E.
    """
    st = st.copy()
    st.merge(method=1, fill_value=0)
    locs = sorted({tr.stats.location for tr in st})
    if locs:
        st = st.select(location=locs[0])
    st.detrend("demean")
    for tr in st:
        if abs(tr.stats.sampling_rate - sr) > 1e-6:
            if tr.stats.sampling_rate > sr:
                tr.filter("lowpass", freq=0.45 * sr, corners=4, zerophase=True)
            tr.resample(sr)
    comps = {}
    for tr in st:
        c = COMP_MAP.get(tr.stats.channel[-1])
        if c and c not in comps:
            comps[c] = tr
    if not all(c in comps for c in "ZNE"):
        return None, None
    t0 = max(comps[c].stats.starttime for c in "ZNE")
    t_end = min(comps[c].stats.endtime for c in "ZNE")
    for c in "ZNE":
        comps[c] = comps[c].slice(t0, t_end)
    L = min(len(comps[c].data) for c in "ZNE")
    if L < 10:
        return None, None
    arr = np.stack([np.asarray(comps[c].data[:L], dtype=np.float32) for c in "ZNE"])
    return arr, t0


def fetch_zne(client, network, station, t1, t2, location="*", channel_patterns=("HH?", "BH?", "EH?", "SH?"),
              sr: float = 100.0):
    """Unduh 3 komponen dari FDSN lalu ubah ke array ZNE 100 Hz.

    Mengembalikan (array (3, L), starttime, pola kanal) atau (None, None, None) bila gagal.
    """
    for pat in channel_patterns:
        try:
            st = client.get_waveforms(network, station, location, pat, t1, t2)
        except Exception:  # noqa: BLE001
            continue
        if len(st) == 0:
            continue
        arr, t0 = stream_to_zne(st, sr)
        if arr is not None:
            return arr, t0, pat
    return None, None, None


def theoretical_arrivals(depth_km: float, dist_deg: float, model_name: str = "iasp91") -> dict:
    """Waktu tempuh P dan S pertama (detik setelah waktu asal) dari model 1D global."""
    from obspy.taup import TauPyModel

    model = _TAUP_CACHE.get(model_name)
    if model is None:
        model = _TAUP_CACHE[model_name] = TauPyModel(model_name)
    depth_km = max(float(depth_km), 0.0)
    out = {}
    for ph, plist in (("P", ["p", "P", "Pn", "Pg", "Pdiff"]), ("S", ["s", "S", "Sn", "Sg", "Sdiff"])):
        arr = model.get_travel_times(source_depth_in_km=depth_km, distance_in_degree=dist_deg,
                                     phase_list=plist)
        out[ph] = float(min(a.time for a in arr)) if arr else np.nan
    return out


_TAUP_CACHE: dict = {}


def events_to_rows(catalog) -> list[dict]:
    rows = []
    for ev in catalog:
        o = ev.preferred_origin() or ev.origins[0]
        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        rows.append({"time": o.time, "lat": o.latitude, "lon": o.longitude,
                     "depth_km": (o.depth or 0) / 1000.0, "mag": m.mag if m else np.nan,
                     "mag_type": m.magnitude_type if m else None,
                     "event_id": str(ev.resource_id).split("=")[-1]})
    return rows
