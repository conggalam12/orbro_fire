
import argparse
import os
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Fire detection with YOLO on video")
    p.add_argument("--weights", default="yolo26m.pt", help="Path to the weights file (.pt)")
    p.add_argument("--video", default=r"Video_AI\a1_fire\phone3.mp4", help="Path to the input video")
    p.add_argument("--output", default=None, help="Output video (default: <video>_fire.mp4)")
    p.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument("--device", default=None, help="Device: 0, 0,1 or cpu (default: auto-select)")
    p.add_argument("--classes", type=int, nargs="*", default=None,
                   help="Only detect these class ids (default: all)")
    p.add_argument("--show", action="store_true", help="Show a window while running (press q to quit)")
    return p.parse_args()


def main():
    args = parse_args()

    weights = Path(args.weights)
    list_video = os.listdir("Video_AI/a1_fire")
    for v in list_video:
        # video = Path(args.video)
        if v.endswith(".mp4") or v.endswith(".avi"):
            video = Path(os.path.join("Video_AI", "a1_fire", v))
            if not weights.is_file():
                raise FileNotFoundError(f"Weights file not found: {weights}")
            if not video.is_file():
                raise FileNotFoundError(f"Video not found: {video}")

            out_path = os.path.join("yolo26m", f"{video.stem}_fire.mp4")

            model = YOLO(str(weights))
            print(f"Model classes: {model.names}")

            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {video}")

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            writer = cv2.VideoWriter(
                str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )

            frame_idx = 0
            fire_frames = 0
            first_fire_time = None
            t0 = time.time()

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                results = model.predict(
                    frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=args.device,
                    classes=args.classes,
                    verbose=False,
                )
                r = results[0]
                n_det = len(r.boxes)

                annotated = r.plot()  # draw bbox + label + score

                if n_det > 0:
                    fire_frames += 1
                    if first_fire_time is None:
                        first_fire_time = frame_idx / fps
                    cv2.putText(annotated, f"FIRE DETECTED ({n_det})", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

                writer.write(annotated)
                frame_idx += 1

                if args.show:
                    cv2.imshow("Fire detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if frame_idx % 50 == 0:
                    print(f"Frame {frame_idx}/{total if total > 0 else '?'}")

            cap.release()
            writer.release()
            if args.show:
                cv2.destroyAllWindows()

            elapsed = time.time() - t0
            print("\n===== RESULTS =====")
            print(f"Total frames processed : {frame_idx}")
            print(f"Frames with fire       : {fire_frames}")
            if first_fire_time is not None:
                print(f"Fire first detected at second: {first_fire_time:.2f}")
            else:
                print("No fire detected in the video.")
            print(f"Average speed          : {frame_idx / max(elapsed, 1e-6):.1f} FPS")
            print(f"Output video           : {out_path}")


if __name__ == "__main__":
    main()