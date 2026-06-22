from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO
from ultralytics.nn import tasks as ultralytics_tasks
from ultralytics.nn.modules import CBAM, ChannelAttention, SpatialAttention


def register_ultralytics_custom_modules() -> None:
    """Expose built-in Ultralytics modules that are absent from parse_model globals."""
    ultralytics_tasks.CBAM = CBAM
    ultralytics_tasks.ChannelAttention = ChannelAttention
    ultralytics_tasks.SpatialAttention = SpatialAttention


def load_yolo_model(model: str | Path, pretrained: str | Path | None = None) -> YOLO:
    register_ultralytics_custom_modules()
    yolo = YOLO(str(model))
    if pretrained:
        yolo.load(str(pretrained))
    return yolo


def yolo_metrics_to_dict(metrics) -> dict:
    box = metrics.box
    speed = getattr(metrics, "speed", {}) or {}
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "fitness": float(getattr(metrics, "fitness", 0.0)),
        "speed_preprocess_ms": float(speed.get("preprocess", 0.0)),
        "speed_inference_ms": float(speed.get("inference", 0.0)),
        "speed_postprocess_ms": float(speed.get("postprocess", 0.0)),
    }
