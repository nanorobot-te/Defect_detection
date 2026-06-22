from __future__ import annotations

from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_WELDING_ROOT = ROOT_DIR / "data" / "The Welding Defect Dataset" / "The Welding Defect Dataset"
WELDING_CLASS_NAMES = ["Bad Weld", "Good Weld", "Defect"]


def _load_class_names(dataset_root: Path) -> list[str]:
    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        return WELDING_CLASS_NAMES

    cfg = yaml.safe_load(data_yaml.read_text()) or {}
    names = cfg.get("names")
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda x: int(x))]
    if isinstance(names, list):
        return [str(name) for name in names]
    return WELDING_CLASS_NAMES


def build_welding_yolo_yaml(dataset_root: Path, output_yaml: Path) -> Path:
    dataset_root = Path(dataset_root).resolve()
    class_names = _load_class_names(dataset_root)
    cfg = {
        "path": str(dataset_root),
        "train": str((dataset_root / "train" / "images").resolve()),
        "val": str((dataset_root / "valid" / "images").resolve()),
        "test": str((dataset_root / "test" / "images").resolve()),
        "nc": len(class_names),
        "names": class_names,
    }
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return output_yaml
