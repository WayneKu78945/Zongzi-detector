"""Run Zongzi object detection using the repository's trained YOLOv8x model."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "yolo8x default best.pt"


def main():
    parser = argparse.ArgumentParser(description="Detect Zongzi using YOLOv8x.")
    parser.add_argument(
        "source", help="Image, folder, video, or webcam index (e.g. 0)."
    )
    parser.add_argument(
        "--weights", type=Path, default=DEFAULT_WEIGHTS,
        help="Path to a trusted YOLO .pt checkpoint."
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Device, e.g. cpu or 0 for GPU.")
    parser.add_argument("--show", action="store_true", help="Display detections in a window.")
    parser.add_argument("--no-save", action="store_true", help="Do not save annotated media.")
    args = parser.parse_args()

    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1.")
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive.")

    weights = args.weights.expanduser().resolve()
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        parser.error(f"Model checkpoint not found or not a .pt file: {weights}")

    # A Git LFS pointer is not the actual binary checkpoint.
    with weights.open("rb") as file:
        if file.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            parser.error("Model is a Git LFS pointer. Run 'git lfs pull' first.")

    if args.source.isdecimal():
        source = int(args.source)
    else:
        source = Path(args.source).expanduser().resolve()
        if not source.exists():
            parser.error(f"Input not found: {source}")
        source = str(source)

    try:
        from ultralytics import YOLO
    except ImportError:
        parser.exit(1, "Install Ultralytics first: python -m pip install ultralytics\n")

    model = YOLO(str(weights))
    if model.task != "detect":
        parser.error(f"Expected an object detection checkpoint; got task {model.task!r}.")

    print(f"Model: {weights.name}")
    print(f"Classes: {model.names}")

    # Streaming prevents videos and webcam feeds from accumulating all results in RAM.
    options = {
        "source": source,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "show": args.show,
        "save": not args.no_save,
        "project": str(ROOT / "runs" / "detect"),
        "name": "predict",
        "exist_ok": False,
        "stream": True,
        "verbose": False,
    }
    if args.device is not None:
        options["device"] = args.device

    results = model.predict(**options)
    total = 0
    save_dir = None

    try:
        for frame, result in enumerate(results, start=1):
            boxes = result.boxes
            count = len(boxes) if boxes is not None else 0
            total += count
            print(f"Frame {frame}: {count} detection(s)")

            if count:
                for cls_id, confidence, xyxy in zip(
                    boxes.cls.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.xyxy.cpu().tolist(),
                ):
                    label = result.names[int(cls_id)]
                    coordinates = ", ".join(f"{v:.1f}" for v in xyxy)
                    print(f"  {label}: {confidence:.2%} | xyxy=({coordinates})")

            if not args.no_save:
                save_dir = getattr(result, "save_dir", None) or save_dir
    except KeyboardInterrupt:
        print("\nInference stopped by user.")
    finally:
        results.close()

    print(f"Total detections across processed frames: {total}")
    if save_dir is not None:
        print(f"Annotated output: {save_dir}")


if __name__ == "__main__":
    main()
