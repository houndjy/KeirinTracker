"""
Reproducible Keirin YOLO training & validation script.
- Auto-detects CUDA / MPS / CPU device
- Uses Keirin color-preserving HSV augmentation (protects 3_red<->7_pink & 1_white<->5_yellow)
- Runs post-training validation and writes model_manifest.json with SHA256 + metrics
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import torch
from ultralytics import YOLO


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_device(pref: str) -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and validate Keirin rider detection YOLO model")
    parser.add_argument("--model", default="yolo11m.pt", help="Base backbone weights (e.g. yolo11m.pt, yolo11s.pt, yolo11n.pt)")
    parser.add_argument("--data", required=True, help="Path to dataset data.yaml")
    parser.add_argument("--imgsz", type=int, default=960, help="Training resolution (640/960/1280)")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (-1 for auto)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--close-mosaic", type=int, default=15, help="Disable mosaic in final N epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="auto", help="auto | 0 | mps | cpu")
    parser.add_argument("--project", default="runs/keirin_train", help="Output runs directory")
    parser.add_argument("--name", default="keirin_model", help="Run name")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: dataset yaml not found: {data_path}", file=sys.stderr)
        return 1

    device = resolve_device(args.device)
    print(f"[train_yolo11] Starting training: model={args.model}, data={data_path}, imgsz={args.imgsz}, device={device}")

    model = YOLO(args.model)
    train_res = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        # Color-preserving HSV augmentation so 3_red<->7_pink and 1_white<->5_yellow stay separable
        hsv_h=0.005,
        hsv_s=0.20,
        hsv_v=0.20,
    )

    save_dir = Path(getattr(train_res, "save_dir", Path(args.project) / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        print(f"[train_yolo11] Warning: best.pt not found at {best_pt}", file=sys.stderr)
        return 1

    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=str(data_path), imgsz=args.imgsz, device=device)

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "backbone": args.model,
        "weights_path": str(best_pt.resolve()),
        "weights_sha256": sha256_file(best_pt),
        "dataset_yaml": str(data_path.resolve()),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "device": device,
        "classes": best_model.names,
        "metrics": {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        },
    }
    manifest_path = save_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[train_yolo11] Validation mAP50={manifest['metrics']['mAP50']:.4f}, manifest saved: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
