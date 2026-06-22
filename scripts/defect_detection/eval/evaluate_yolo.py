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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a YOLO checkpoint on a welding split.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default=str(DEFAULT_WELDING_ROOT))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", default=None)
    parser.add_argument("--tta", action="store_true", help="Enable Ultralytics test-time augmentation.")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = ROOT_DIR / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    out_dir = Path(args.output).parent if args.output else checkpoint.resolve().parents[1]
    data_yaml = build_welding_yolo_yaml(Path(args.dataset_root), out_dir / "welding_yolo.yaml")
    metrics = load_yolo_model(checkpoint).val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(out_dir),
        name=f"{args.split}_eval_tta" if args.tta else f"{args.split}_eval",
        exist_ok=True,
        augment=args.tta,
    )
    result = yolo_metrics_to_dict(metrics)
    result.update(
        {
            "checkpoint": str(checkpoint),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "tta": args.tta,
        }
    )
    suffix = "_tta" if args.tta else ""
    output = Path(args.output) if args.output else out_dir / f"{args.split}{suffix}_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
