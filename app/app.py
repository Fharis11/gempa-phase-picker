"""Aplikasi demo Gradio: deteksi fase P/S dari rekaman seismik.

Jalankan (lokal atau Colab):
    python app/app.py --model exports/phasepicker.onnx --demo exports/demo_samples.npz [--share]

Fitur:
    - tab "Peta Indonesia": gempa & stasiun GEOFON, lingkaran jarak S−P, episenter perkiraan,
      dan seismogram per stasiun (data dari notebook 08)
    - pilih contoh rekaman (test set STEAD) atau unggah file MiniSEED/SAC 3 komponen
    - "Analisis": seluruh rekaman diproses sekaligus
    - "Putar ulang real-time": data diumpankan bertahap seperti aliran stasiun, terlihat latensinya
Model berjalan dengan ONNX Runtime (CPU), tanpa PyTorch.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seisphase.infer import onnx_predict_fn  # noqa: E402
from seisphase.stream import online_predict_iter, picks_from_prob, sliding_predict  # noqa: E402

SR = 100.0
DISCLAIMER = ("⚠️ Proyek belajar/riset. Bukan sistem peringatan dini resmi. "
              "Untuk informasi gempa di Indonesia, rujuk BMKG.")


def load_demo(path):
    if not path or not Path(path).exists():
        return None
    d = np.load(path, allow_pickle=False)
    return {"waves": d["waves"], "true_p": d["true_p"], "true_s": d["true_s"], "names": d["names"]}


def read_upload(file_path):
    import obspy

    from seisphase.fdsn import stream_to_zne

    st = obspy.read(file_path)
    x, t0 = stream_to_zne(st, SR)
    if x is None:
        raise ValueError("File harus berisi 3 komponen (Z, N/1, E/2).")
    return x, str(t0)


def make_fig(x, prob, picks, true_p=None, true_s=None, upto=None, title=""):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    L = x.shape[1]
    t = np.arange(L) / SR
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.25, 0.25, 0.25, 0.25])
    n = upto if upto is not None else L
    for i, name in enumerate("ZNE"):
        fig.add_trace(go.Scattergl(x=t[:n], y=x[i, :n], mode="lines", line=dict(width=1, color="#333"),
                                   name=name, showlegend=False), row=i + 1, col=1)
        fig.update_yaxes(title_text=name, row=i + 1, col=1)
    if prob is not None:
        m = prob.shape[1]
        fig.add_trace(go.Scattergl(x=t[:m], y=prob[0], name="P", line=dict(color="#1f77b4")), row=4, col=1)
        fig.add_trace(go.Scattergl(x=t[:m], y=prob[1], name="S", line=dict(color="#d62728")), row=4, col=1)
        fig.update_yaxes(title_text="prob", range=[0, 1.05], row=4, col=1)
    for pk in picks:
        fig.add_vline(x=pk["time_s"], line=dict(color="#1f77b4" if pk["phase"] == "P" else "#d62728", dash="dash"))
    for v, c in ((true_p, "#1f77b4"), (true_s, "#d62728")):
        if v is not None and np.isfinite(v):
            fig.add_vline(x=v / SR, line=dict(color=c, width=3), opacity=0.35)
    fig.update_xaxes(range=[0, L / SR], title_text="waktu (s) — garis tebal = label, putus-putus = prediksi", row=4, col=1)
    fig.update_layout(height=620, margin=dict(l=40, r=10, t=40, b=40), title=title)
    return fig


def build_app(model_path, demo_path, thr=(0.5, 0.5), map_dir=None):
    import gradio as gr

    predict = onnx_predict_fn(model_path)
    demo = load_demo(demo_path)
    map_dir = map_dir or Path(model_path).parent
    choices = [str(n) for n in demo["names"]] if demo else []

    def get_input(source, demo_choice, upload):
        if source == "Contoh (test STEAD)":
            if not demo:
                raise gr.Error("File demo tidak ditemukan.")
            k = choices.index(demo_choice)
            return demo["waves"][k].astype(np.float32), float(demo["true_p"][k]), float(demo["true_s"][k]), demo_choice
        if upload is None:
            raise gr.Error("Unggah file MiniSEED/SAC dulu.")
        x, t0 = read_upload(upload)
        return x, None, None, f"unggahan, mulai {t0}"

    def table(picks):
        return [[p["phase"], round(p["time_s"], 2), round(p["prob"], 3)] for p in picks]

    def analyze(source, demo_choice, upload, thr_p, thr_s):
        x, tp, ts, title = get_input(source, demo_choice, upload)
        t0 = time.time()
        prob = sliding_predict(x, predict, 3001, 500)
        picks = picks_from_prob(prob, thr_p, thr_s, SR)
        dt = time.time() - t0
        info = f"{x.shape[1]/SR:.0f} s data diproses dalam {dt:.2f} s (CPU, ONNX)"
        return make_fig(x, prob, picks, tp, ts, title=title), table(picks), info

    def replay(source, demo_choice, upload, thr_p, thr_s, speed):
        x, tp, ts, title = get_input(source, demo_choice, upload)
        step = 200
        for t, prob in online_predict_iter(x, predict, 3001, step):
            # pick hanya dari bagian yang sudah "stabil" (≥ 3 s sebelum data terbaru)
            stable = max(t - int(3 * SR), 0)
            picks = picks_from_prob(prob[:, :stable], thr_p, thr_s, SR) if stable > 0 else []
            yield make_fig(x, prob, picks, tp, ts, upto=t, title=f"{title} — real-time t={t/SR:.0f}s"), table(picks), \
                f"latensi pick ≈ 3 s | data masuk: {t/SR:.0f} s"
            time.sleep(max(0.02, (step / SR) / speed))

    with gr.Blocks(title="Pendeteksi Fase Gempa P/S") as ui:
        gr.Markdown("# Pendeteksi Fase Gelombang Gempa (P/S)\n" + DISCLAIMER)
        with gr.Tabs():
            with gr.Tab("Analisis rekaman"):
                with gr.Row():
                    with gr.Column(scale=1):
                        source = gr.Radio(["Contoh (test STEAD)", "Unggah file"], value="Contoh (test STEAD)",
                                          label="Sumber data")
                        demo_choice = gr.Dropdown(choices, value=choices[0] if choices else None, label="Contoh rekaman")
                        upload = gr.File(label="MiniSEED / SAC (3 komponen)", type="filepath")
                        thr_p = gr.Slider(0.05, 0.95, float(thr[0]), step=0.05, label="Ambang P")
                        thr_s = gr.Slider(0.05, 0.95, float(thr[1]), step=0.05, label="Ambang S")
                        speed = gr.Slider(1, 20, 5, step=1, label="Kecepatan putar ulang (×)")
                        btn = gr.Button("Analisis", variant="primary")
                        btn_rt = gr.Button("Putar ulang real-time")
                        info = gr.Markdown()
                    with gr.Column(scale=3):
                        plot = gr.Plot()
                        tbl = gr.Dataframe(headers=["fase", "waktu (s)", "prob"], label="Pick")
                inputs = [source, demo_choice, upload, thr_p, thr_s]
                btn.click(analyze, inputs, [plot, tbl, info])
                btn_rt.click(replay, inputs + [speed], [plot, tbl, info])
            with gr.Tab("Peta Indonesia"):
                build_map_tab(gr, ui, map_dir, predict, thr)
    return ui


def build_map_tab(gr, ui, map_dir, predict, thr):
    """Tab peta: gempa & stasiun GEOFON di Indonesia (data dari notebook 08)."""
    import pandas as pd

    from seisphase.mapviz import (STATION_HEADERS, estimate_location, event_stations, haversine_km,
                                  make_map, station_table, summarize_events)

    map_dir = Path(map_dir)
    picks_path = map_dir / "indonesia_picks.csv"
    if not picks_path.exists():
        gr.Markdown("Data peta belum ada. Jalankan **notebook 08** (bagian 8.5) supaya file "
                    "`exports/indonesia_picks.csv` dan `exports/indonesia_waves.npz` terbentuk.")
        return
    picks = pd.read_csv(picks_path)
    st_path = map_dir / "indonesia_stations.csv"
    if st_path.exists():
        stations = pd.read_csv(st_path)
    else:
        stations = (picks[["net", "sta", "sta_lat", "sta_lon"]].drop_duplicates("sta")
                    .rename(columns={"sta_lat": "lat", "sta_lon": "lon"}))
    wav_path = map_dir / "indonesia_waves.npz"
    waves = np.load(wav_path) if wav_path.exists() else None
    events = summarize_events(picks, thr[0])
    default = events.loc[events["n_p"].idxmax(), "label"] if len(events) else None
    mag_min, mag_max = float(events["mag"].min()), float(events["mag"].max())

    gr.Markdown("Titik = gempa (warna = kedalaman), segitiga = stasiun. Lingkaran putus-putus = jarak dari "
                "selisih S−P; bintang = lokasi katalog USGS; silang biru = perkiraan dari pick P model. "
                "Garis tebal di seismogram = waktu tiba teoretis (TauP), bukan pick analis.")
    with gr.Row():
        with gr.Column(scale=1):
            minmag = gr.Slider(mag_min, max(mag_max, mag_min + 0.1), mag_min, step=0.1, label="Magnitudo minimum")
            ev_dd = gr.Dropdown(list(events["label"]), value=default, label="Pilih gempa")
            ev_info = gr.Markdown()
            sta_dd = gr.Dropdown([], label="Lihat seismogram stasiun")
        with gr.Column(scale=3):
            map_plot = gr.Plot()
    sta_tbl = gr.Dataframe(headers=STATION_HEADERS, label="Stasiun untuk gempa terpilih")
    wave_plot = gr.Plot()

    def filt(mm):
        e = events[events["mag"] >= mm]
        return gr.update(choices=list(e["label"]), value=e["label"].iloc[0] if len(e) else None)

    def show_event(label, mm):
        vis = events[events["mag"] >= mm]
        if not label or label not in set(events["label"]):
            return make_map(vis, stations), "", [], gr.update(choices=[], value=None)
        e = events[events["label"] == label].iloc[0]
        st = event_stations(picks, e["event_id"], thr[0], thr[1])
        est = estimate_location(st)
        fig = make_map(vis, stations, sel_event=e.to_dict(), sel_stations=st, est=est)
        md = (f"**M{e['mag']:.1f}**, kedalaman **{e['depth_km']:.0f} km** ({e['kelas']})  \n"
              f"Lokasi katalog: {e['lat']:.2f}, {e['lon']:.2f}  \n"
              f"P terdeteksi di **{int(e['n_p'])}** dari {int(e['n_sta'])} stasiun")
        if est is not None:
            err = float(haversine_km(e["lat"], e["lon"], est["lat"], est["lon"]))
            md += f"  \nPerkiraan model: {est['lat']:.2f}, {est['lon']:.2f} (selisih **{err:.0f} km**)"
        else:
            md += "  \nPerkiraan lokasi butuh ≥ 3 stasiun dengan pick P."
        avail = [s for s in st["sta"] if waves is not None and f"{e['event_id']}__{s}" in waves.files]
        return fig, md, station_table(st), gr.update(choices=avail, value=avail[0] if avail else None)

    def show_station(label, sta):
        if not label or not sta or waves is None:
            return None
        e = events[events["label"] == label].iloc[0]
        key = f"{e['event_id']}__{sta}"
        if key not in waves.files:
            return None
        x = waves[key].astype(np.float32)
        prob = sliding_predict(x, predict, 3001, 500)
        pk = picks_from_prob(prob, thr[0], thr[1], SR)
        r = picks[(picks["event_id"] == e["event_id"]) & (picks["sta"] == sta)].iloc[0]
        tp = r.get("P_theory_s", np.nan) * SR
        ts = r.get("S_theory_s", np.nan) * SR
        return make_fig(x, prob, pk, tp, ts, title=f"GE.{sta} — {label}")

    minmag.change(filt, minmag, ev_dd)
    ev_dd.change(show_event, [ev_dd, minmag], [map_plot, ev_info, sta_tbl, sta_dd])
    sta_dd.change(show_station, [ev_dd, sta_dd], wave_plot)
    ui.load(show_event, [ev_dd, minmag], [map_plot, ev_info, sta_tbl, sta_dd])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "exports" / "phasepicker.onnx"))
    ap.add_argument("--demo", default=str(ROOT / "exports" / "demo_samples.npz"))
    ap.add_argument("--share", action="store_true", help="buat tautan publik sementara (Colab)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 untuk Docker/VPS")
    ap.add_argument("--map-dir", default=None, help="folder data peta (default: folder model)")
    a = ap.parse_args()
    thr = (0.5, 0.5)
    thr_file = Path(a.model).with_suffix(".json")
    if thr_file.exists():
        j = json.loads(thr_file.read_text())
        thr = (j.get("thr_p", 0.5), j.get("thr_s", 0.5))
        print("ambang dari", thr_file.name, ":", thr)
    build_app(a.model, a.demo, thr, a.map_dir).launch(share=a.share, server_name=a.host, server_port=a.port)
