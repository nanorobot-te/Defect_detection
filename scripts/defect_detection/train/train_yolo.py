from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT_DIR / "src"
for path in (ROOT_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from defect_detection.data.welding_yolo_dataset import DEFAULT_WELDING_ROOT, build_welding_yolo_yaml
from defect_detection.model.basemodel.detector.yolo_detector import load_yolo_model, yolo_metrics_to_dict


def _resolve_model(model: str) -> str:
    candidate = ROOT_DIR / model
    return str(candidate if candidate.exists() else model)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO detector on the local welding defect dataset.")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model or repo-relative YAML path.")
    parser.add_argument("--pretrained", default=None, help="Optional weights used to initialize compatible layers for custom YAML models.")
    parser.add_argument("--name", default="welding_yolov8n")
    parser.add_argument("--dataset-root", default=str(DEFAULT_WELDING_ROOT))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--project", default="outputs/detection")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument(
        "--augmentation",
        choices=["default", "strong"],
        default="default",
        help="Use Ultralytics defaults or the stronger Kaggle-derived welding profile.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    project = ROOT_DIR / args.project
    data_yaml = build_welding_yolo_yaml(
        Path(args.dataset_root),
        project / "configs" / "welding_yolo.yaml",
    )
    model_path = _resolve_model(args.model)
    model = load_yolo_model(model_path, args.pretrained)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(project),
        "name": args.name,
        "exist_ok": True,
        "seed": args.seed,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "close_mosaic": args.close_mosaic,
        "cos_lr": args.cos_lr,
        "plots": True,
        "verbose": True,
    }
    if args.augmentation == "strong":
        train_kwargs.update(
            {
                "hsv_h": 0.015,
                "hsv_s": 0.7,
                "hsv_v": 0.4,
                "degrees": 10.0,
                "translate": 0.1,
                "scale": 0.5,
                "shear": 2.0,
                "fliplr": 0.5,
                "mosaic": 1.0,
                "mixup": 0.1,
            }
        )
    model.train(**train_kwargs)
    run_dir = project / args.name
    best = run_dir / "weights" / "best.pt"
    eval_model = load_yolo_model(best if best.exists() else model_path)
    metrics = eval_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(run_dir),
        name="test",
        exist_ok=True,
    )
    out = yolo_metrics_to_dict(metrics)
    out.update({
        "model": args.model,
        "pretrained": args.pretrained,
        "name": args.name,
        "dataset": str(Path(args.dataset_root).resolve()),
        "split": "test",
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "close_mosaic": args.close_mosaic,
        "cos_lr": args.cos_lr,
        "augmentation": args.augmentation,
    })
    (run_dir / "test_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
