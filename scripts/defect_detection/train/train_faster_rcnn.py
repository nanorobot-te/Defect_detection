from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT_DIR / "src"
for path in (ROOT_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from defect_detection.data import WeldingDetectionDataset, detection_collate_fn
from defect_detection.data.welding_yolo_dataset import DEFAULT_WELDING_ROOT
from defect_detection.model.basemodel.detector.faster_rcnn_detector import (
    build_faster_rcnn_resnet50_fpn,
)
from defect_detection.trainer.detection_metrics import compute_detection_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN R50-FPN on welding YOLO labels.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_WELDING_ROOT))
    parser.add_argument("--name", default="welding_faster_rcnn_r50_fpn")
    parser.add_argument("--project", default="outputs/detection")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-images", type=int, default=None, help="Limit every split for smoke tests.")
    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    if device == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    index = int(device.split(",")[0])
    return torch.device(f"cuda:{index}")


def limit_dataset(dataset, max_images: int | None):
    if max_images is None or len(dataset) <= max_images:
        return dataset
    return Subset(dataset, range(max_images))


def move_target(target, device: torch.device):
    return {key: value.to(device) for key, value in target.items()}


@torch.inference_mode()
def evaluate(model, loader, device, num_classes: int, score_threshold: float):
    model.eval()
    predictions = []
    targets_all = []
    elapsed = 0.0
    seen = 0

    for images, targets in loader:
        images = [image.to(device) for image in images]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        outputs = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - start
        seen += len(images)
        predictions.extend(
            {key: value.detach().cpu() for key, value in output.items()}
            for output in outputs
        )
        targets_all.extend(
            {key: value.detach().cpu() for key, value in target.items()}
            for target in targets
        )

    metrics = compute_detection_metrics(
        predictions,
        targets_all,
        num_classes=num_classes,
        score_threshold=score_threshold,
    )
    metrics["num_images"] = seen
    metrics["inference_ms_per_image"] = elapsed / max(seen, 1) * 1000.0
    return metrics


def save_checkpoint(path: Path, model, optimizer, epoch: int, metrics, args, class_names):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "args": vars(args),
            "class_names": class_names,
        },
        path,
    )


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    root = Path(args.dataset_root)
    run_dir = ROOT_DIR / args.project / args.name
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    train_full = WeldingDetectionDataset(root, split="train", augment=True)
    val_full = WeldingDetectionDataset(root, split="val", augment=False)
    test_full = WeldingDetectionDataset(root, split="test", augment=False)
    class_names = train_full.class_names
    train_ds = limit_dataset(train_full, args.max_images)
    val_ds = limit_dataset(val_full, args.max_images)
    test_ds = limit_dataset(test_full, args.max_images)

    loader_kwargs = {
        "batch_size": args.batch,
        "num_workers": args.workers,
        "collate_fn": detection_collate_fn,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = build_faster_rcnn_resnet50_fpn(
        num_classes=train_full.num_classes,
        pretrained=args.pretrained,
    ).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            parameters,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    amp_enabled = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history = []
    best_map = -1.0
    print(
        json.dumps(
            {
                "method": "Faster R-CNN R50-FPN",
                "dataset": str(root.resolve()),
                "classes": class_names,
                "train_images": len(train_ds),
                "val_images": len(val_ds),
                "test_images": len(test_ds),
                "device": str(device),
                "pretrained": args.pretrained,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        batches = 0
        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [move_target(target, device) for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu())
            batches += 1
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": loss_sum / max(batches, 1),
            "lr": optimizer.param_groups[0]["lr"],
        }
        should_evaluate = epoch == 1 or epoch == args.epochs or epoch % args.eval_interval == 0
        if should_evaluate:
            val_metrics = evaluate(
                model,
                val_loader,
                device,
                num_classes=train_full.num_classes,
                score_threshold=args.score_threshold,
            )
            record.update({f"val_{key}": value for key, value in val_metrics.items()})
            if val_metrics["map50_95"] > best_map:
                best_map = float(val_metrics["map50_95"])
                save_checkpoint(
                    weights_dir / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    val_metrics,
                    args,
                    class_names,
                )
        save_checkpoint(weights_dir / "last.pt", model, optimizer, epoch, record, args, class_names)
        history.append(record)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False))
        print(json.dumps(record, ensure_ascii=False))

    best_path = weights_dir / "best.pt"
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(
        model,
        test_loader,
        device,
        num_classes=train_full.num_classes,
        score_threshold=args.score_threshold,
    )
    test_metrics.update(
        {
            "method": "Faster R-CNN R50-FPN",
            "dataset": str(root.resolve()),
            "classes": class_names,
            "best_epoch": int(checkpoint["epoch"]),
            "split": "test",
        }
    )
    (run_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2, ensure_ascii=False)
    )
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
