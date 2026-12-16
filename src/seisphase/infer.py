"""Memuat model terlatih, membuat predict_fn (PyTorch/ONNX), dan ekspor ONNX."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import TrainConfig


def load_model(ckpt_path, device=None):
    import torch

    from .models import build_model

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TrainConfig.from_dict(ck["cfg"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


def torch_predict_fn(model, device=None, amp: bool = True):
    import torch

    device = device or next(model.parameters()).device
    use_amp = amp and device.type == "cuda"

    @torch.no_grad()
    def fn(batch: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        return torch.softmax(logits.float(), dim=1).cpu().numpy()
    return fn


def export_onnx(model, path, window: int = 3001, opset: int = 17) -> Path:
    """Ekspor model + softmax. Panjang waktu tetap (window); ukuran batch dinamis."""
    import torch

    class WithSoftmax(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return torch.softmax(self.m(x), dim=1)

    wrapped = WithSoftmax(model).eval().cpu()
    dummy = torch.randn(1, 3, window)
    path = Path(path)
    kw = dict(input_names=["x"], output_names=["prob"],
              dynamic_axes={"x": {0: "batch"}, "prob": {0: "batch"}}, opset_version=opset)
    try:
        torch.onnx.export(wrapped, dummy, str(path), dynamo=False, **kw)
    except TypeError:  # PyTorch lama belum punya argumen dynamo
        torch.onnx.export(wrapped, dummy, str(path), **kw)
    return path


def onnx_predict_fn(onnx_path, providers=None):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def fn(batch: np.ndarray) -> np.ndarray:
        return sess.run(None, {name: np.ascontiguousarray(batch, dtype=np.float32)})[0]
    return fn


def quantize_onnx_dynamic(src, dst) -> Path:
    """Kuantisasi dinamis INT8 (bobot) — model lebih kecil, CPU lebih cepat."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    return Path(dst)
