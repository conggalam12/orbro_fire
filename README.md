# Fire Detection in Video with YOLO

`fire_detect.py` runs a YOLO model (Ultralytics, YOLO26 / RT-DETR weights) over every video in a folder, draws the detections, writes an annotated output video, and reports detection statistics and FPS.

## Features

- Batch processing: runs on every `.mp4` / `.avi` file in `Video_AI/a1_fire/`
- Draws bounding boxes, labels, and confidence scores on each frame
- Overlays a `FIRE DETECTED (n)` banner on frames that contain detections
- Overlays a running **Avg FPS** counter on each frame
- Per-video report: frames processed, frames with fire, time of first detection
- Two FPS metrics per video (full pipeline and inference only) plus an overall summary table
- Optional live preview window

## Requirements

- Python 3.8+
- [Ultralytics](https://docs.ultralytics.com/) and OpenCV
- A trained fire-detection weights file (`.pt`)
- A GPU is recommended for real-time speed, but CPU works too

```bash
pip install -U ultralytics opencv-python
```

## Folder layout

```
.
├── fire_detect.py
├── best.pt                  # your weights file
├── Video_AI/
│   └── a1_fire/             # input videos (.mp4 / .avi)
│       ├── phone1.mp4
│       └── phone3.mp4
└── rt-detr/                 # output videos (create this folder first)
    ├── phone1_fire.mp4
    └── phone3_fire.mp4
```

> **Important:** create the `rt-detr/` output folder before running. If it is missing, OpenCV's `VideoWriter` cannot create the file and will produce no output.

## Usage

Basic run:

```bash
python fire_detect.py --weights best.pt
```

With custom thresholds, on GPU 0, with a live preview:

```bash
python fire_detect.py --weights best.pt --conf 0.4 --device 0 --show
```

Only detect specific class ids:

```bash
python fire_detect.py --weights best.pt --classes 0 1
```

Press `q` in the preview window to stop the current video.

## Arguments

| Argument    | Default                        | Description                                           |
|-------------|--------------------------------|-------------------------------------------------------|
| `--weights` | `rt-detr.pt`                   | Path to the weights file (`.pt`)                      |
| `--conf`    | `0.25`                         | Confidence threshold                                  |
| `--iou`     | `0.45`                         | IoU threshold for NMS                                 |
| `--imgsz`   | `640`                          | Inference image size                                  |
| `--device`  | auto                           | Device: `0`, `0,1`, or `cpu`                          |
| `--classes` | all                            | Only detect these class ids                           |
| `--show`    | off                            | Show a preview window while running                   |
| `--video`   | `Video_AI\a1_fire\phone3.mp4`  | Currently unused (see Notes)                          |
| `--output`  | none                           | Currently unused (see Notes)                          |

## Output

For each input video `name.mp4`, an annotated video is written to `rt-detr/name_fire.mp4`.

Each frame shows:

- Bounding boxes with class label and confidence
- A red `FIRE DETECTED (n)` banner when `n` objects are detected
- A green `Avg FPS: xx.x` counter

### Console report (per video)

```
===== RESULTS =====
Video                  : phone3.mp4
Total frames processed : 1200
Frames with fire       : 413
Fire first detected at second: 8.40
Average FPS (full pipeline)  : 35.7
Average FPS (inference only) : 58.9
Output video           : rt-detr/phone3_fire.mp4
```

### Overall summary (after all videos)

```
===== OVERALL SUMMARY =====
Video                           Frames  FPS (pipeline)  FPS (inference)
phone1.mp4                         900            38.2             61.5
phone3.mp4                        1200            35.7             58.9
-----------------------------------------------------------------------
Total frames                      2100
Overall average FPS (pipeline)  : 36.8
Overall average FPS (inference) : 59.9
Mean of per-video pipeline FPS  : 37.0
```

The numbers above are illustrative, not measured results.

## How FPS is measured

| Metric                   | What it includes                                              | Meaning                              |
|--------------------------|---------------------------------------------------------------|--------------------------------------|
| **FPS (full pipeline)**  | Reading frames, inference, drawing, and writing the video     | Real end-to-end speed of the script  |
| **FPS (inference only)** | Only the `model.predict` call                                 | Raw speed of the model               |
| **Overall average**      | Total frames divided by total time across all videos          | More accurate than averaging per-video FPS |

The first frames of each video can be slower because of GPU warm-up, which slightly lowers the average on short videos.

## Notes

- The script currently iterates over all videos in `Video_AI/a1_fire/` (hard-coded). The `--video` and `--output` arguments are parsed but not used.
- The model is reloaded for each video. Moving `YOLO(...)` above the loop would avoid the repeated loading.
- Detection is binary: a frame counts as "fire" if the model returns at least one box above `--conf`. If your model has several classes (for example fire and smoke), use `--classes` to restrict detection.

## Troubleshooting

| Problem                                   | Likely cause / fix                                                              |
|-------------------------------------------|---------------------------------------------------------------------------------|
| `FileNotFoundError: Weights file not found` | Check the `--weights` path                                                    |
| `RuntimeError: Could not open video`      | Unsupported codec or corrupted file; try re-encoding with ffmpeg                |
| Output video is empty or missing          | The `rt-detr/` folder does not exist                                            |
| Too many false positives                  | Increase `--conf` (for example `0.4` to `0.5`)                                  |
| Missed detections                         | Lower `--conf`, or increase `--imgsz`                                           |
| Slow processing                           | Use `--device 0` for GPU, reduce `--imgsz`, or run without `--show`             |
