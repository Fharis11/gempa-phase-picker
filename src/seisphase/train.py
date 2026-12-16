"""Loop training yang tahan putus sesi Colab (resume dari last.pt)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import SAMPLING_RATE, TrainConfig
from .examples import NoisePool
from .metrics import evaluate_both
from .models import build_model, count_params, phase_loss
from .torch_data import PhaseDataset
from .utils import _to_jsonable, seed_everything


def _py(obj):
    """Ubah objek (berisi numpy) menjadi tipe Python murni."""
    return json.loads(json.dumps(obj, default=_to_jsonable))


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_indices(meta: pd.DataFrame, cfg: TrainConfig):
    split = meta["split"].to_numpy()
    rng = np.random.default_rng(cfg.seed)
    tr = np.flatnonzero(split == "train")
    dev = np.flatnonzero(split == "dev")
    if cfg.max_train_samples and len(tr) > cfg.max_train_samples:
        tr = np.sort(rng.choice(tr, cfg.max_train_samples, replace=False))
    if cfg.max_dev_samples and len(dev) > cfg.max_dev_samples:
        dev = np.sort(np.random.default_rng(0).choice(dev, cfg.max_dev_samples, replace=False))
    return tr, dev


def make_loaders(waves, meta, cfg: TrainConfig):
    tr, dev = split_indices(meta, cfg)
    noise_tr = tr[meta["is_noise"].to_numpy()[tr]]
    pool = NoisePool(waves, noise_tr, cfg.window) if len(noise_tr) else None
    ds_tr = PhaseDataset(waves, meta, tr, cfg, train=True, noise_pool=pool)
    ds_dev = PhaseDataset(waves, meta, dev, cfg, train=False)
    kw = dict(num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())
    # Worker train TIDAK persisten: dibuat ulang tiap epoch sehingga seed augmentasi
    # dan nilai epoch (set_epoch) ikut berganti.
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                       persistent_workers=False, **kw)
    dl_dev = DataLoader(ds_dev, batch_size=cfg.batch_size * 2, shuffle=False,
                        persistent_workers=cfg.num_workers > 0, **kw)
    return ds_tr, dl_tr, ds_dev, dl_dev


@torch.no_grad()
def predict_loader(model, loader, device, amp: bool = True, cfg: TrainConfig | None = None,
                   keep_prob: bool = False):
    """Prediksi seluruh loader. Mengembalikan DataFrame (true/pred/score P dan S) + loss rata-rata."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    rows = {k: [] for k in ("true_p", "true_s", "pred_p", "score_p", "pred_s", "score_s")}
    probs = []
    total, n = 0.0, 0
    for x, y, ps in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        if cfg is not None:
            total += phase_loss(logits, y, cfg.loss, cfg.class_weights, cfg.focal_gamma).item() * len(x)
            n += len(x)
        prob = torch.softmax(logits.float(), dim=1)
        vp, ip = prob[:, 0].max(dim=-1)
        vs, is_ = prob[:, 1].max(dim=-1)
        rows["pred_p"].append(ip.cpu().numpy().astype(float))
        rows["score_p"].append(vp.cpu().numpy().astype(float))
        rows["pred_s"].append(is_.cpu().numpy().astype(float))
        rows["score_s"].append(vs.cpu().numpy().astype(float))
        rows["true_p"].append(ps[:, 0].numpy().astype(float))
        rows["true_s"].append(ps[:, 1].numpy().astype(float))
        if keep_prob:
            probs.append(prob[:, :2].half().cpu().numpy())
    df = pd.DataFrame({k: np.concatenate(v) for k, v in rows.items()})
    out = {"df": df, "loss": total / max(n, 1)}
    if keep_prob:
        out["prob"] = np.concatenate(probs)
    return out


def _lr_lambda(cfg: TrainConfig, steps_per_epoch: int):
    warm = max(cfg.warmup_epochs * steps_per_epoch, 1)
    total = max(cfg.epochs * steps_per_epoch, warm + 1)

    def f(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(total - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f


def fit(cfg: TrainConfig, waves, meta, run_dir, device=None, resume: bool = True) -> dict:
    """Latih model; simpan best.pt (skor dev terbaik), last.pt (untuk resume), history.json."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")
    seed_everything(cfg.seed)
    device = device or get_device()

    ds_tr, dl_tr, ds_dev, dl_dev = make_loaders(waves, meta, cfg)
    model = build_model(cfg).to(device)
    print(f"Model {cfg.model}: {count_params(model):,} parameter | train={len(ds_tr)} dev={len(ds_dev)} | {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg, len(dl_tr)))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {k: [] for k in ("train_loss", "dev_loss", "dev_P_f1", "dev_S_f1", "dev_P_res_mae_s",
                               "dev_S_res_mae_s", "lr", "epoch_time_s")}
    start_epoch, best, bad = 0, -1.0, 0
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        history, start_epoch, best, bad = ck["history"], ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"Resume dari epoch {start_epoch} (skor terbaik {best:.4f})")
    if start_epoch >= cfg.epochs or bad >= cfg.patience:
        print("Training sudah selesai sebelumnya.")
        return history

    tol = cfg.tol_s * SAMPLING_RATE
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        ds_tr.set_epoch(epoch)
        model.train()
        run_loss, nb = 0.0, 0
        pbar = tqdm(dl_tr, desc=f"epoch {epoch+1}/{cfg.epochs}", leave=False)
        for x, y, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = phase_loss(logits, y, cfg.loss, cfg.class_weights, cfg.focal_gamma)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            nb += 1
            if nb % 50 == 0:
                pbar.set_postfix(loss=f"{run_loss/nb:.4f}")
        ev = predict_loader(model, dl_dev, device, cfg.amp, cfg)
        m = evaluate_both(ev["df"], cfg.eval_threshold, cfg.eval_threshold, tol)
        history["train_loss"].append(run_loss / max(nb, 1))
        history["dev_loss"].append(ev["loss"])
        history["dev_P_f1"].append(m["P_f1"])
        history["dev_S_f1"].append(m["S_f1"])
        history["dev_P_res_mae_s"].append(m["P_res_mae_s"])
        history["dev_S_res_mae_s"].append(m["S_res_mae_s"])
        history["lr"].append(opt.param_groups[0]["lr"])
        history["epoch_time_s"].append(time.time() - t0)
        score = (m["P_f1"] + m["S_f1"]) / 2
        improved = score > best
        if improved:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "epoch": epoch,
                        "dev_metrics": _py(m)}, run_dir / "best.pt")
        else:
            bad += 1
        history = _py(history)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "history": history, "epoch": epoch,
                    "best": best, "bad": bad}, last)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"epoch {epoch+1:02d} | train {history['train_loss'][-1]:.4f} | dev {ev['loss']:.4f} | "
              f"P_F1 {m['P_f1']:.3f} S_F1 {m['S_f1']:.3f} | P_MAE {m['P_res_mae_s']:.3f}s "
              f"S_MAE {m['S_res_mae_s']:.3f}s | {history['epoch_time_s'][-1]:.0f}s {'*' if improved else ''}")
        if bad >= cfg.patience:
            print(f"Early stopping: {cfg.patience} epoch tanpa perbaikan.")
            break
    return history
