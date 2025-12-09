"""
Foggy Cityscapes training script for YOLOv11l (fog-compatible config).
Uses the local modified ultralytics under F:/Paper/src/ultralytics to avoid pip-installed mismatches.
"""

from pathlib import Path
import sys

# Force using local modified ultralytics
ROOT = Path(__file__).resolve().parents[1]
LOCAL_ULTRALYTICS = ROOT / "src" / "ultralytics"
if str(LOCAL_ULTRALYTICS) not in sys.path:
    sys.path.insert(0, str(LOCAL_ULTRALYTICS))

from ultralytics import YOLO


def train(args) -> None:
    project = ROOT / "runs" / "detect"
    name = args.name or "foggy_yolo11l_city_experiment"
    data_cfg = Path(args.data or (ROOT / "dataset_cityscapes_foggy.yaml"))
    model_cfg = Path(args.model or (ROOT / "yolo11_compatible_foggy.yaml"))

    if args.resume:
        ckpt = project / name / "weights" / "last.pt"
        model = YOLO(str(ckpt)) if ckpt.exists() else YOLO(str(model_cfg))
    else:
        model = YOLO(str(model_cfg))


    train_kwargs = dict(
        data=str(data_cfg),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project),
        name=name,
        exist_ok=True,
        resume=args.resume,
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.01,
        amp=False,
        pretrained=not args.resume,
        cache=args.cache,
        patience=50,
        save_period=10,
        val=True,
        plots=True,
        single_cls=False,
    )
    results = model.train(**train_kwargs)

    if results and hasattr(results, "results_dict"):
        metrics = results.results_dict
        print(f"mAP50: {metrics.get('metrics/mAP50-0.5', 'N/A')}")
        print(f"mAP50-95: {metrics.get('metrics/mAP50-95', 'N/A')}")
        print(f"precision: {metrics.get('metrics/precision', 'N/A')}")
        print(f"recall: {metrics.get('metrics/recall', 'N/A')}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train foggy YOLOv11l on Cityscapes foggy dataset")
    parser.add_argument("--resume", action="store_true", help="resume from last.pt if available")
    parser.add_argument("--model", type=str, default=None, help="path to model yaml/pt (default: yolo11_foggy_physics.yaml)")
    parser.add_argument("--data", type=str, default=None, help="path to dataset yaml (default: dataset_cityscapes_foggy.yaml)")
    parser.add_argument("--name", type=str, default=None, help="run name (default: foggy_yolo11l_city_experiment)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--cache", type=str, default="disk", help="cache mode: disk/ram/False")
    args = parser.parse_args()

    train(args)
