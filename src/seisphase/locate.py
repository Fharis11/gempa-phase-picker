"""Estimasi lokasi episenter sederhana dari pick P (dan S) beberapa stasiun.

Metode: grid search dengan model kecepatan homogen. Untuk tiap titik grid, waktu asal
(origin time) dihitung analitis sebagai rata-rata (t_obs - t_tempuh); titik dengan RMS
residual terkecil dipilih. Ini pendekatan edukatif, bukan pengganti lokasi resmi BMKG.
"""
from __future__ import annotations

import numpy as np

R_EARTH = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def locate_grid(sta_lat, sta_lon, t_p, t_s=None, vp: float = 6.0, vs: float = 3.46,
                lat_range=None, lon_range=None, depths=(10.0,), step_deg: float = 0.05,
                pad_deg: float = 2.0) -> dict:
    sta_lat = np.asarray(sta_lat, float)
    sta_lon = np.asarray(sta_lon, float)
    t_p = np.asarray(t_p, float)
    if lat_range is None:
        lat_range = (sta_lat.min() - pad_deg, sta_lat.max() + pad_deg)
    if lon_range is None:
        lon_range = (sta_lon.min() - pad_deg, sta_lon.max() + pad_deg)
    lats = np.arange(lat_range[0], lat_range[1] + 1e-9, step_deg)
    lons = np.arange(lon_range[0], lon_range[1] + 1e-9, step_deg)
    G_lat, G_lon = np.meshgrid(lats, lons, indexing="ij")
    best = {"rms_s": np.inf}
    obs = [t_p]
    vel = [vp]
    if t_s is not None:
        obs.append(np.asarray(t_s, float))
        vel.append(vs)
    for dep in depths:
        epi = haversine_km(G_lat[..., None], G_lon[..., None], sta_lat, sta_lon)  # (nlat, nlon, nsta)
        hypo = np.sqrt(epi ** 2 + dep ** 2)
        tt = [hypo / v for v in vel]
        diffs = []
        for o, t in zip(obs, tt):
            m = np.isfinite(o)
            diffs.append((o[m] - t[..., m]))
        d = np.concatenate(diffs, axis=-1)
        t0 = d.mean(axis=-1, keepdims=True)
        rms = np.sqrt(((d - t0) ** 2).mean(axis=-1))
        k = np.unravel_index(np.argmin(rms), rms.shape)
        if rms[k] < best["rms_s"]:
            best = {"lat": float(G_lat[k]), "lon": float(G_lon[k]), "depth_km": float(dep),
                    "origin_rel_s": float(t0[k][0]), "rms_s": float(rms[k])}
    return best
