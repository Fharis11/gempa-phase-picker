"""Peta interaktif gempa & stasiun (Plotly Scattergeo), dipakai notebook 08 dan aplikasi.

Bagian perhitungan (lingkaran jarak S−P, ringkasan event, estimasi lokasi) murni
NumPy/Pandas sehingga bisa diuji tanpa Plotly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .locate import R_EARTH, haversine_km, locate_grid

VP, VS = 6.0, 3.46
K_SP = VP * VS / (VP - VS)          # km per detik selisih S−P (≈ 8,2)
DEEP_KM = 70.0
COL_SHALLOW, COL_DEEP, COL_STA, COL_EST = "#D85A30", "#7F77DD", "#1D9E75", "#378ADD"
BOUNDS = dict(lat=(-12.0, 7.0), lon=(93.0, 142.0))


# ------------------------------------------------------------------ perhitungan

def sp_to_epicentral_km(sp_s: float, depth_km: float = 0.0) -> float:
    """Selisih S−P (detik) -> jarak episentral (km), model kecepatan homogen."""
    if sp_s is None or not np.isfinite(sp_s) or sp_s <= 0:
        return np.nan
    hyp = sp_s * K_SP
    return float(np.sqrt(max(hyp ** 2 - max(depth_km, 0.0) ** 2, 0.0)))


def circle_points(lat: float, lon: float, radius_km: float, n: int = 120):
    """Titik-titik lingkaran (great circle) berjari-jari radius_km di sekitar (lat, lon)."""
    lat1, lon1 = np.radians(lat), np.radians(lon)
    d = radius_km / R_EARTH
    brg = np.linspace(0, 2 * np.pi, n)
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(brg))
    lon2 = lon1 + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 540) % 360 - 180


def _to_seconds(series) -> np.ndarray:
    t = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    return (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def summarize_events(picks: pd.DataFrame, thr_p: float = 0.5) -> pd.DataFrame:
    """Satu baris per event: lokasi, magnitudo, jumlah stasiun, jumlah P terdeteksi."""
    d = picks.copy()
    if "status" in d:
        d["data_ok"] = d["status"].eq("ok")
    else:
        d["data_ok"] = True
    ps = d["P_score"] if "P_score" in d else pd.Series(np.nan, index=d.index)
    pr = d["P_res_s"] if "P_res_s" in d else pd.Series(np.nan, index=d.index)
    d["p_ok"] = d["data_ok"] & (ps >= thr_p) & (pr.abs() <= 2.0)
    ev = d.groupby("event_id").agg(time=("time", "first"), lat=("lat", "first"), lon=("lon", "first"),
                                   depth_km=("depth_km", "first"), mag=("mag", "first"),
                                   n_sta=("sta", "size"), n_data=("data_ok", "sum"), n_p=("p_ok", "sum"))
    ev = ev.reset_index().sort_values("time").reset_index(drop=True)
    ev["kelas"] = np.where(ev["depth_km"] >= DEEP_KM, "menengah-dalam", "dangkal")
    ev["label"] = [f"{str(t)[:16].replace('T', ' ')} | M{m:.1f} | h={h:.0f} km | P di {int(p)}/{int(n)} stasiun"
                   for t, m, h, p, n in zip(ev["time"], ev["mag"], ev["depth_km"], ev["n_p"], ev["n_sta"])]
    return ev


def event_stations(picks: pd.DataFrame, event_id: str, thr_p: float = 0.5, thr_s: float = 0.5) -> pd.DataFrame:
    """Tabel stasiun untuk satu event + jari-jari lingkaran dari S−P (bila P dan S terdeteksi)."""
    g = picks[picks["event_id"] == event_id].copy()
    for c in ("P_score", "S_score", "P_res_s", "S_res_s", "P_abs_time", "S_abs_time"):
        if c not in g:
            g[c] = np.nan
    g["dist_km"] = g["dist_deg"] * 111.19
    data_ok = g["status"].eq("ok") if "status" in g else pd.Series(True, index=g.index)
    g["p_ok"] = data_ok & (g["P_score"] >= thr_p) & (g["P_res_s"].abs() <= 2.0)
    g["s_ok"] = data_ok & (g["S_score"] >= thr_s) & (g["S_res_s"].abs() <= 3.0)
    tp, ts = _to_seconds(g["P_abs_time"]), _to_seconds(g["S_abs_time"])
    g["sp_s"] = np.where(g["p_ok"] & g["s_ok"], ts - tp, np.nan)
    g["radius_km"] = [sp_to_epicentral_km(sp, h) for sp, h in zip(g["sp_s"], g["depth_km"])]
    g["p_time_s"] = tp
    return g.sort_values("dist_km").reset_index(drop=True)


def estimate_location(st: pd.DataFrame, depths=(10, 30, 60, 100, 150, 250), vp: float = 7.0,
                      min_sta: int = 3):
    """Episenter dari waktu pick P absolut beberapa stasiun (grid search). None bila < min_sta."""
    ok = st[st["p_ok"] & np.isfinite(st["p_time_s"])]
    if len(ok) < min_sta:
        return None
    t = ok["p_time_s"].to_numpy()
    return locate_grid(ok["sta_lat"].to_numpy(), ok["sta_lon"].to_numpy(), t - t.min(), vp=vp,
                       depths=depths, step_deg=0.05)


def station_table(st: pd.DataFrame) -> list[list]:
    rows = []
    for _, r in st.iterrows():
        data_ok = r.get("status", "ok") == "ok"
        rows.append([
            r["sta"], f"{r['dist_km']:.0f}",
            "-" if not data_ok or not np.isfinite(r["P_score"]) else f"{r['P_score']:.2f}",
            "data tidak tersedia" if not data_ok else (f"{r['P_res_s']:+.2f}" if r["p_ok"] else "tidak terdeteksi"),
            f"{r['S_score']:.2f}" if data_ok and np.isfinite(r["S_score"]) else "-",
            f"{r['sp_s']:.1f}" if np.isfinite(r["sp_s"]) else "-",
        ])
    return rows


STATION_HEADERS = ["stasiun", "jarak (km)", "prob P", "residual P (s)", "prob S", "S−P (s)"]


# ------------------------------------------------------------------ figure Plotly

def make_map(events: pd.DataFrame, stations: pd.DataFrame | None = None, sel_event: dict | None = None,
             sel_stations: pd.DataFrame | None = None, est: dict | None = None, height: int = 520,
             title: str = ""):
    """Peta Indonesia: event (warna = kelas kedalaman), stasiun, lingkaran S−P, episenter perkiraan."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for kelas, col in (("dangkal", COL_SHALLOW), ("menengah-dalam", COL_DEEP)):
        e = events[events["kelas"] == kelas]
        if not len(e):
            continue
        fig.add_trace(go.Scattergeo(
            lon=e["lon"], lat=e["lat"], mode="markers", name=f"gempa {kelas}",
            marker=dict(size=4 + (e["mag"] - 4.3).clip(lower=0) * 5, color=col, opacity=0.6,
                        line=dict(width=0.5, color="white")),
            text=e["label"], hoverinfo="text"))
    if stations is not None and len(stations):
        fig.add_trace(go.Scattergeo(
            lon=stations["lon"], lat=stations["lat"], mode="markers+text", name="stasiun",
            marker=dict(symbol="triangle-up", size=10, color=COL_STA, line=dict(width=0.8, color="white")),
            text=stations["sta"], textposition="top right", textfont=dict(size=9, color="#555"),
            hovertext=[f"{n}.{s}" for n, s in zip(stations.get("net", ["GE"] * len(stations)), stations["sta"])],
            hoverinfo="text"))
    if sel_stations is not None:
        first = True
        for _, r in sel_stations.iterrows():
            if np.isfinite(r["radius_km"]) and r["radius_km"] > 0:
                la, lo = circle_points(r["sta_lat"], r["sta_lon"], r["radius_km"])
                fig.add_trace(go.Scattergeo(
                    lon=lo, lat=la, mode="lines", name="jarak dari S−P", showlegend=first,
                    line=dict(color=COL_STA, width=1, dash="dash"), hoverinfo="skip"))
                first = False
        hit = sel_stations[sel_stations["p_ok"]]
        miss = sel_stations[~sel_stations["p_ok"]]
        for d, name, col in ((hit, "P terdeteksi", COL_STA), (miss, "P tidak terdeteksi", "#A32D2D")):
            if len(d):
                fig.add_trace(go.Scattergeo(
                    lon=d["sta_lon"], lat=d["sta_lat"], mode="markers", name=name,
                    marker=dict(symbol="triangle-up", size=15, color="rgba(0,0,0,0)", line=dict(width=2, color=col)),
                    hovertext=d["sta"], hoverinfo="text"))
    if sel_event is not None:
        fig.add_trace(go.Scattergeo(
            lon=[sel_event["lon"]], lat=[sel_event["lat"]], mode="markers", name="episenter katalog",
            marker=dict(symbol="star", size=16, color="#2C2C2A", line=dict(width=1, color="white")),
            hovertext=[sel_event.get("label", "")], hoverinfo="text"))
        if est is not None:
            err = float(haversine_km(sel_event["lat"], sel_event["lon"], est["lat"], est["lon"]))
            fig.add_trace(go.Scattergeo(
                lon=[sel_event["lon"], est["lon"]], lat=[sel_event["lat"], est["lat"]], mode="lines",
                line=dict(color="#888", width=1), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scattergeo(
                lon=[est["lon"]], lat=[est["lat"]], mode="markers", name=f"perkiraan model ({err:.0f} km)",
                marker=dict(symbol="x", size=13, color=COL_EST), hoverinfo="name"))
    fig.update_geos(
        projection_type="mercator", resolution=50, showland=True, landcolor="#ECEBE6",
        showocean=True, oceancolor="#EEF4FA", showcountries=True, countrycolor="#B4B2A9",
        coastlinecolor="#888780", lataxis_range=list(BOUNDS["lat"]), lonaxis_range=list(BOUNDS["lon"]))
    if sel_event is not None:
        fig.update_geos(lataxis_range=[sel_event["lat"] - 4, sel_event["lat"] + 4],
                        lonaxis_range=[sel_event["lon"] - 7, sel_event["lon"] + 7])
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=36 if title else 8, b=0), title=title,
                      legend=dict(orientation="h", y=-0.02, x=0, font=dict(size=11)))
    return fig
