"""Uji modul inti tanpa GPU/PyTorch/data asli (pakai sinyal sintetis).

Jalankan:  python tests/test_core.py      (atau: pytest tests/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seisphase.baseline import aic_pick, classic_sta_lta, stalta_pick  # noqa: E402
from seisphase.config import AugConfig, TrainConfig  # noqa: E402
from seisphase.examples import make_example, make_labels, normalize, NoisePool  # noqa: E402
from seisphase.io_stead import (_stead_to_zne, normalize_metadata, parse_snr,  # noqa: E402
                                quality_flags, select_subset)
from seisphase.locate import haversine_km, locate_grid  # noqa: E402
from seisphase.metrics import evaluate_phase, match_picks, sweep_thresholds  # noqa: E402
from seisphase.split import check_leakage, group_split  # noqa: E402
from seisphase.stream import build_pseudo_continuous, picks_from_prob, sliding_predict  # noqa: E402

SR = 100


def synth_trace(p=800, s=1600, L=6000, snr=20.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((3, L)).astype(np.float32)
    t = np.arange(L)
    for onset, amp, chans in ((p, snr, [0]), (s, 2 * snr, [1, 2])):
        env = np.where(t >= onset, np.exp(-(t - onset) / 300.0), 0.0)
        burst = env * np.sin(2 * np.pi * 5.0 * (t - onset) / SR)
        for c in chans:
            x[c] += amp * burst.astype(np.float32)
    return x


def test_normalize_and_labels():
    x = synth_trace()
    xn = normalize(x)
    assert abs(xn.mean(axis=1)).max() < 1e-4 and abs(xn.std() - 1) < 1e-3
    y = make_labels(3001, 1000.0, 2000.0, 20)
    assert y.shape == (3, 3001)
    assert y[0].argmax() == 1000 and y[1].argmax() == 2000
    assert np.all(y[2] >= 0) and np.allclose(y.sum(0)[:500], 1.0)
    y2 = make_labels(3001, np.nan, 5000.0, 20)  # S di luar jendela
    assert y2[0].max() == 0 and y2[1].max() == 0 and np.allclose(y2[2], 1)


def test_make_example_positions():
    x = synth_trace(p=800, s=1600)
    positions = []
    for k in range(300):
        rng = np.random.default_rng(k)
        xe, ye, pw, sw = make_example(x, 800, 1600, rng, train=True, aug=AugConfig())
        assert xe.shape == (3, 3001) and ye.shape == (3, 3001) and np.isfinite(xe).all()
        if np.isfinite(pw):
            assert ye[0].argmax() == int(round(pw))
            positions.append(pw)
            assert 100 <= pw < 2901, pw
    positions = np.array(positions)
    # dengan p_shift_pad, P harus bisa muncul jauh setelah 800 sampel
    assert positions.max() > 1500, positions.max()
    # mode evaluasi deterministik untuk rng yang sama
    a = make_example(x, 800, 1600, np.random.default_rng(5), train=False)
    b = make_example(x, 800, 1600, np.random.default_rng(5), train=False)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]
    # di mode evaluasi tidak ada padding: P tetap di jendela & label benar
    assert 100 <= a[2] <= 800
    # trace noise: tanpa label
    xn, yn, pw, sw = make_example(np.random.default_rng(1).standard_normal((3, 6000)), np.nan, np.nan,
                                  np.random.default_rng(2), train=True)
    assert np.isnan(pw) and np.isnan(sw) and np.allclose(yn[2], 1)


def test_example_window_contains_onset():
    """Sinyal di jendela harus benar-benar memuat onset P di posisi p_win."""
    x = synth_trace(p=800, s=1600, snr=50)
    aug = AugConfig(p_add_noise=0, p_channel_drop=0, p_gap=0, p_flip=0, p_shift_pad=1.0)
    for k in range(50):
        xe, ye, pw, sw = make_example(x, 800, 1600, np.random.default_rng(k), train=True, aug=aug)
        pw = int(pw)
        before = np.abs(xe[0, max(pw - 100, 0):pw]).mean()
        after = np.abs(xe[0, pw:pw + 100]).mean()
        assert after > 5 * before, (k, pw, before, after)


def test_gap_avoids_phases():
    x = synth_trace()
    aug = AugConfig(p_gap=1.0, p_add_noise=0, p_channel_drop=0, p_flip=0, p_shift_pad=0)
    for k in range(100):
        xe, ye, pw, sw = make_example(x, 800, 1600, np.random.default_rng(k), train=True, aug=aug)
        if np.isfinite(pw):
            seg = xe[:, int(pw) - 5:int(pw) + 5]
            assert np.abs(seg).sum() > 0


def test_noise_pool():
    waves = np.random.default_rng(0).standard_normal((5, 3, 6000)).astype(np.float16)
    pool = NoisePool(waves, [1, 3], 3001)
    n = pool(np.random.default_rng(0))
    assert n.shape == (3, 3001) and abs(n.std() - 1) < 1e-2


def test_stalta_and_aic():
    step = np.concatenate([np.random.default_rng(0).standard_normal(300) * 0.1,
                           np.random.default_rng(1).standard_normal(300) * 5])
    assert abs(aic_pick(step) - 300) <= 3
    r = classic_sta_lta(step, 20, 100)
    assert r[:99].max() == 0 and r.argmax() > 300
    errs_p, errs_s = [], []
    for seed in range(10):
        x = synth_trace(p=900, s=1900, snr=10, seed=seed)
        out = stalta_pick(x)
        errs_p.append(out["p_idx"] - 900)
        errs_s.append(out["s_idx"] - 1900)
    assert np.nanmax(np.abs(errs_p)) <= 20, errs_p   # ±0,2 s
    assert np.nanmax(np.abs(errs_s)) <= 30, errs_s
    noise = np.random.default_rng(3).standard_normal((3, 6000)).astype(np.float32)
    assert stalta_pick(noise, thr_p=6.0)["p_score"] < 6.0


def test_metrics():
    true = np.array([100, 200, np.nan, np.nan, 300])
    pred = np.array([105, 400, 50, np.nan, 300])
    score = np.array([0.9, 0.9, 0.9, 0.1, 0.2])
    m = evaluate_phase(true, pred, score, thr=0.5, tol_samples=10)
    # idx0 TP; idx1 salah posisi (FN+FP); idx2 FP; idx3 TN; idx4 skor rendah -> FN
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 2, 2, 1), m
    assert abs(m["res_mean_s"] - 0.05) < 1e-9
    sw = sweep_thresholds(true, pred, score, [0.1, 0.5], 10)
    assert sw.loc[0, "tp"] == 2  # ambang 0,1 menangkap idx4
    tp, fp, fn, res = match_picks([100, 205, 900], [102, 200, 500], 10)
    assert (tp, fp, fn) == (2, 1, 1) and sorted(res.tolist()) == [-2.0, 5.0]


def _fake_predict(batch):
    """Model palsu: P = Gaussian di sekitar lonjakan terbesar kanal Z dalam jendela."""
    B, C, W = batch.shape
    t = np.arange(W)
    out = np.zeros((B, 3, W), dtype=np.float32)
    for b in range(B):
        z = np.abs(batch[b, 0])
        i = int(z.argmax())
        if z[i] > 8 * np.median(z):
            out[b, 0] = np.exp(-0.5 * ((t - i) / 20) ** 2)
        out[b, 2] = 1 - out[b, 0]
    return out


def test_sliding_predict():
    L = 20000
    x = np.random.default_rng(0).standard_normal((3, L)).astype(np.float32) * 0.1
    spikes = [2500, 9000, 15500]
    for sp in spikes:
        x[0, sp] = 50.0
    for merge in ("taper", "mean", "max"):
        prob = sliding_predict(x, _fake_predict, window=3001, stride=1000, merge=merge)
        assert prob.shape == (3, L)
        picks = picks_from_prob(prob, thr_p=0.3, thr_s=0.99)
        got = sorted(p["sample"] for p in picks if p["phase"] == "P")
        assert len(got) == 3 and all(abs(g - s) <= 2 for g, s in zip(got, spikes)), (merge, got)
    short = sliding_predict(x[:, :1000], _fake_predict, window=3001)
    assert short.shape == (3, 1000)


def test_pseudo_continuous():
    rng = np.random.default_rng(0)
    n_noise, n_eq = 6, 3
    waves = [np.random.default_rng(i).standard_normal((3, 6000)).astype(np.float32) for i in range(n_noise)]
    ps = []
    for i in range(n_eq):
        waves.append(synth_trace(p=700 + 100 * i, s=1500 + 100 * i, seed=100 + i))
        ps.append((700 + 100 * i, 1500 + 100 * i))
    waves = np.stack(waves)
    meta = pd.DataFrame({"p_arrival_sample": [np.nan] * n_noise + [p for p, _ in ps],
                         "s_arrival_sample": [np.nan] * n_noise + [s for _, s in ps]})
    sig, labels = build_pseudo_continuous(waves, meta, range(n_noise), range(n_noise, n_noise + n_eq),
                                          n_segments=9, eq_every=3, rng=rng)
    assert sig.shape[1] == 9 * 6000 - 8 * 200
    p_labels = [s for ph, s in labels if ph == "P"]
    assert len(p_labels) == 3
    for pl in p_labels:
        before = np.abs(sig[0, pl - 100:pl]).mean()
        after = np.abs(sig[0, pl:pl + 100]).mean()
        assert after > 3 * before


def test_split_no_leakage():
    df = pd.DataFrame({"source_id": np.repeat([f"ev{i}" for i in range(200)], 5),
                       "trace_name": [f"t{i}" for i in range(1000)], "is_noise": False})
    df["split"] = group_split(df, seed=1)
    info = check_leakage(df)
    assert info["n_leaked_groups"] == 0
    frac = df["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.8) < 0.02 and abs(frac["test"] - 0.1) < 0.02


def test_io_helpers():
    assert abs(parse_snr("[56.79999924 55.40000153 47.40000153]") - 53.2) < 0.01
    assert np.isnan(parse_snr("None")) and parse_snr(12) == 12.0
    arr = np.zeros((6000, 3))
    arr[:, 0], arr[:, 1], arr[:, 2] = 1, 2, 3   # E, N, Z
    z = _stead_to_zne(arr)
    assert z.shape == (3, 6000) and z[0, 0] == 3 and z[1, 0] == 2 and z[2, 0] == 1
    sb = pd.DataFrame({
        "trace_name": ["a", "b", "c", "d"],
        "trace_p_arrival_sample": [500, np.nan, 700, 800],
        "trace_s_arrival_sample": [900, np.nan, 600, 1200],
        "path_ep_distance_km": [10, np.nan, 30, 40],
        "trace_snr_db": ["[10 20 30]", None, "[5 5 5]", "[7 7 7]"],
        "source_id": ["e1", None, "e2", "e3"],
    })
    df = normalize_metadata(sb)
    assert {"p_arrival_sample", "s_arrival_sample", "source_distance_km", "snr_db"} <= set(df.columns)
    assert df["is_noise"].tolist() == [False, True, False, False]
    assert df.loc[1, "source_id"] == "noise_b"
    flags = quality_flags(df)
    assert flags.loc[2, "s_before_p"] and not flags.loc[0, "any_bad"]
    sub = select_subset(df, df, n_eq=10, n_noise=10, seed=0)
    assert len(sub) == 3 and sub["is_noise"].sum() == 1  # baris 'c' dibuang (S sebelum P)
    # nama kolom lain (Iquique: huruf besar)
    iq = normalize_metadata(pd.DataFrame({"trace_name": ["x"], "trace_P_arrival_sample": [100],
                                          "trace_S_arrival_sample": [300]}))
    assert iq.loc[0, "p_arrival_sample"] == 100 and iq.loc[0, "s_arrival_sample"] == 300


def test_locate():
    sta_lat = np.array([-6.0, -6.8, -7.5, -6.4, -7.9])
    sta_lon = np.array([106.5, 107.6, 106.9, 108.4, 108.0])
    ev_lat, ev_lon, dep, vp, vs = -7.0, 107.3, 10.0, 6.0, 3.46
    d = np.sqrt(haversine_km(ev_lat, ev_lon, sta_lat, sta_lon) ** 2 + dep ** 2)
    t_p, t_s = 3.0 + d / vp, 3.0 + d / vs
    out = locate_grid(sta_lat, sta_lon, t_p, t_s, depths=(5, 10, 20), step_deg=0.02)
    assert abs(out["lat"] - ev_lat) < 0.05 and abs(out["lon"] - ev_lon) < 0.05, out
    assert abs(out["origin_rel_s"] - 3.0) < 0.5 and out["rms_s"] < 0.2


def test_config_roundtrip(tmp=Path("/tmp/cfg_test.json")):
    cfg = TrainConfig(run_name="x", filters=(4, 8, 16))
    cfg.save(tmp)
    cfg2 = TrainConfig.load(tmp)
    assert cfg2.filters == (4, 8, 16) and cfg2.aug.noise_scale == cfg.aug.noise_scale


def test_trace_level_evaluation():
    from seisphase.evaluation import (choose_thresholds, model_trace_predictions,
                                      sample_indices, stalta_trace_predictions, summarize)
    n = 12
    waves, ps, ss = [], [], []
    for i in range(n):
        if i < 8:
            p, s = 600 + 50 * i, 1400 + 60 * i
            w = synth_trace(p=p, s=s, snr=15, seed=i)
        else:
            p, s = np.nan, np.nan
            w = np.random.default_rng(i).standard_normal((3, 6000)).astype(np.float32)
        waves.append(w); ps.append(p); ss.append(s)
    waves = np.stack(waves)
    meta = pd.DataFrame({"trace_name": [f"t{i}" for i in range(n)], "p_arrival_sample": ps,
                         "s_arrival_sample": ss, "is_noise": [i >= 8 for i in range(n)],
                         "snr_db": 10.0, "split": ["dev"] * 6 + ["test"] * 6})
    idx = np.arange(n)
    df = model_trace_predictions(waves, meta, idx, _fake_predict, stride=500)
    assert len(df) == n and {"true_p", "pred_p", "snr_db"} <= set(df.columns)
    eq = df[df["true_p"].notna()]
    assert (np.abs(eq["pred_p"] - eq["true_p"]) <= 30).mean() >= 0.75, eq[["true_p", "pred_p"]]
    th = choose_thresholds(df, tol_samples=50)
    summ = summarize(df, th["thr_p"], th["thr_s"], 50, "fake")
    assert summ["P_recall"] >= 0.75
    df2 = stalta_trace_predictions(waves, meta, idx, thr_p=3.0, thr_s=3.0)
    eq2 = df2[df2["true_p"].notna()]
    assert (np.abs(eq2["pred_p"] - eq2["true_p"]) <= 20).all()
    assert len(sample_indices(meta, "test", 4, noise_frac=0.5)) == 4


def test_online_iter():
    from seisphase.stream import online_predict_iter
    L = 12000
    x = np.random.default_rng(0).standard_normal((3, L)).astype(np.float32) * 0.1
    x[0, 7000] = 50.0
    seen = None
    last_t = 0
    for t, prob in online_predict_iter(x, _fake_predict, step=500):
        assert prob.shape == (3, t) and t > last_t
        last_t = t
        if seen is None and t > 7000 and prob[0].max() > 0.5:
            seen = t
    assert last_t == L and seen is not None and abs(int(prob[0].argmax()) - 7000) <= 2


def test_mapviz_calculations():
    from seisphase.mapviz import (K_SP, circle_points, estimate_location, event_stations,
                                  sp_to_epicentral_km, station_table, summarize_events)
    assert abs(sp_to_epicentral_km(10.0, 0) - 10 * K_SP) < 1e-9
    assert np.isnan(sp_to_epicentral_km(np.nan, 10)) and sp_to_epicentral_km(1.0, 500) == 0.0
    la, lo = circle_points(-7.0, 110.0, 100.0)
    d = haversine_km(-7.0, 110.0, la, lo)
    assert np.allclose(d, 100.0, atol=0.5)
    ev_lat, ev_lon, dep = -8.0, 111.0, 30.0
    t_origin = pd.Timestamp("2024-05-01T10:00:00Z")
    stas = [("AAA", -7.0, 110.0), ("BBB", -7.2, 112.5), ("CCC", -9.3, 111.8), ("DDD", -6.5, 111.5), ("EEE", -9.0, 109.5)]
    rows = []
    for k, (name, la_, lo_) in enumerate(stas):
        epi = float(haversine_km(ev_lat, ev_lon, la_, lo_))
        hyp = np.hypot(epi, dep)
        tp, ts = hyp / 7.0, hyp / (7.0 / 1.73)
        ok = k != 4
        rows.append({"event_id": "ev1", "time": str(t_origin), "lat": ev_lat, "lon": ev_lon, "depth_km": dep,
                     "mag": 5.2, "sta": name, "sta_lat": la_, "sta_lon": lo_, "dist_deg": epi / 111.19,
                     "status": "ok" if k != 3 else "data tidak tersedia",
                     "P_score": 0.9 if ok else 0.2, "P_res_s": 0.1, "S_score": 0.8, "S_res_s": 0.2,
                     "P_abs_time": str(t_origin + pd.Timedelta(seconds=tp)) if k != 3 else np.nan,
                     "S_abs_time": str(t_origin + pd.Timedelta(seconds=ts)) if k != 3 else np.nan})
    rows.append({**rows[0], "event_id": "ev2", "depth_km": 150.0, "time": "2024-06-01 00:00:00+00:00"})
    picks = pd.DataFrame(rows)
    ev = summarize_events(picks)
    assert list(ev.event_id) == ["ev1", "ev2"] and ev.loc[0, "n_sta"] == 5
    assert ev.loc[1, "kelas"] == "menengah-dalam" and "M5.2" in ev.loc[0, "label"]
    st = event_stations(picks, "ev1")
    assert st["dist_km"].is_monotonic_increasing and int(st["p_ok"].sum()) == 3
    r = st.set_index("sta").loc["AAA"]
    assert np.isfinite(r.radius_km) and abs(r.radius_km - r.dist_km) < 0.25 * r.dist_km
    est = estimate_location(st)
    assert est is not None and float(haversine_km(ev_lat, ev_lon, est["lat"], est["lon"])) < 30, est
    tbl = station_table(st)
    assert len(tbl) == 5 and any("tidak tersedia" in str(x) for row in tbl for x in row)


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"OK    {n}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"GAGAL {n}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} lulus")
    sys.exit(1 if failed else 0)
