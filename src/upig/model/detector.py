"""Inference wrapper around the verbatim U-PIG v5-XAI module.

Loads ``upig_v5_xai_best.pt`` produced by the training notebook (``weights_only=True``), keeps
the VAL-selected per-mode thresholds, and serializes access to the model with a lock.
The classifier is never modified by the explanation stack.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import upig_v5_xai as M

log = logging.getLogger(__name__)
MODES = tuple(M.MODES)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Prediction:
    label: str                    # "phishing" | "benign"
    phishing_logit: float
    phishing_probability: float
    threshold: float
    requested_mode: str
    effective_mode: str
    available: dict = field(default_factory=dict)

    @property
    def prediction(self) -> str:  # v1 API wording
        return self.label.upper()

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "prediction": self.prediction,
            "phishing_logit": self.phishing_logit,
            "phishing_probability": self.phishing_probability,
            "threshold": self.threshold,
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "available_modalities": self.available,
            "probability_calibrated": False,
        }


class UPIGv5Detector:
    def __init__(self, model: M.UPIGXAI, scalers: dict, thresholds: dict, *, device: torch.device,
                 checkpoint_path: Path | None = None, checkpoint_sha256: str = "", untrained: bool = False,
                 meta: dict | None = None):
        for mode in MODES:
            th = thresholds.get(mode)
            if not isinstance(th, (int, float)) or not 0 < float(th) < 1:
                raise ValueError(f"Invalid threshold for mode {mode}: {th}")
        self.model = model.eval()
        self.scalers = {k: np.asarray(v, dtype=np.float32) for k, v in scalers.items()}
        self.thresholds = {k: float(thresholds[k]) for k in MODES}
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        self.checkpoint_sha256 = checkpoint_sha256
        self.untrained = untrained
        self.meta = meta or {}
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "auto") -> "UPIGv5Detector":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing U-PIG v5 checkpoint: {path}")
        if isinstance(device, str):
            from ..config import resolve_device
            device = resolve_device(device)
        model, scalers, thresholds = M.load_detector(str(path), device=device)
        ckpt_meta = {}
        try:  # cheap second read of light metadata (weights_only keeps it safe)
            raw = torch.load(str(path), map_location="cpu", weights_only=True)
            ckpt_meta = {k: raw.get(k) for k in ("epoch", "run_mode", "val_f1", "val_eligible_counts",
                                                  "graph_mask_weight", "edge_drop", "node_drop")}
        except Exception:  # pragma: no cover - metadata is optional
            pass
        log.info("U-PIG v5 loaded from %s (hparams=%s)", path, model.hparams)
        return cls(model, scalers, thresholds, device=device, checkpoint_path=path,
                   checkpoint_sha256=file_sha256(path), meta=ckpt_meta)

    @classmethod
    def random_init(cls, seed: int = 0, *, d: int = 32, image_size: int = 96, graph_layers: int = 2,
                    device: str = "cpu") -> "UPIGv5Detector":
        """UNTRAINED model for tests and contract checks only. Its outputs carry no meaning."""
        torch.manual_seed(seed)
        model = M.UPIGXAI(d=d, image_size=image_size, graph_layers=graph_layers).to(device)
        scalers = {"url_mean": np.zeros(len(M.URL_NUMERIC_NAMES), np.float32),
                   "url_scale": np.ones(len(M.URL_NUMERIC_NAMES), np.float32),
                   "html_mean": np.zeros(len(M.HTML_KEYS), np.float32),
                   "html_scale": np.ones(len(M.HTML_KEYS), np.float32)}
        return cls(model, scalers, {m: 0.5 for m in MODES}, device=torch.device(device), untrained=True,
                   meta={"warning": "random initialization, test only"})

    # ------------------------------------------------------------------ inference
    @property
    def hparams(self) -> dict:
        return dict(self.model.hparams)

    def info(self) -> dict:
        return {
            "architecture": M.ARCH_VERSION,
            "hparams": self.hparams,
            "thresholds": self.thresholds,
            "device": str(self.device),
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "checkpoint_sha256": self.checkpoint_sha256,
            "untrained": self.untrained,
            **({"checkpoint_meta": self.meta} if self.meta else {}),
        }

    def prepare(self, url: str, html: str | None = None, screenshot: str | Path | Image.Image | None = None) -> dict:
        try:
            return M.prepare_local_batch(url, html=html, screenshot=screenshot, scalers=self.scalers,
                                         hparams=self.model.hparams, device=self.device)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            if screenshot is None:
                raise
            log.warning("Screenshot unreadable (%s); continuing without the IMAGE node", type(exc).__name__)
            return M.prepare_local_batch(url, html=html, screenshot=None, scalers=self.scalers,
                                         hparams=self.model.hparams, device=self.device)

    def predict_batch(self, batch: dict, requested_mode: str = "full") -> Prediction:
        mode = M.effective_mode(batch, requested_mode)
        with self.lock, torch.inference_mode():
            logit = float(self.model(batch, mode).float()[0])
        prob = float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64)))
        if not np.isfinite(prob):
            raise RuntimeError("Non-finite U-PIG output")
        threshold = self.thresholds[mode]
        h, i = M.MODES[mode]
        return Prediction(label="phishing" if prob >= threshold else "benign", phishing_logit=logit,
                          phishing_probability=prob, threshold=threshold, requested_mode=requested_mode,
                          effective_mode=mode, available={"url": True, "html": h, "image": i})

    def predict(self, url: str, html: str | None = None, screenshot=None, requested_mode: str = "full") -> Prediction:
        return self.predict_batch(self.prepare(url, html, screenshot), requested_mode)
