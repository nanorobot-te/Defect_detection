from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT_DIR / "src"
for path in (ROOT_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from defect_detection.data.welding_yolo_dataset import DEFAULT_WELDING_ROOT
from defect_detection.model.basemodel.detector.yolo_detector import load_yolo_model


def parse_args():
    parser = argparse.ArgumentParser(description="Generate YOLO detection visualizations.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default=str(DEFAULT_WELDING_ROOT))
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--num-images", type=int, default=24)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output-dir", default="outputs/detection/predict")
    return parser.parse_args()


def main():
    args = parse_args()
    image_dir = Path(args.dataset_root).resolve() / args.split / "images"
    images = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])[: args.num_images]
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT_DIR / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    model = load_yolo_model(checkpoint)
    model.predict(
        source=[str(p) for p in images],
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        save=True,
        save_txt=True,
    )
    print(f"Wrote YOLO predictions to {out_dir}")


if __name__ == "__main__":
    main()
