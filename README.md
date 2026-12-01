# crowd-heatmap-analytics

Person tracking with YOLO + ByteTrack and a decaying spatial occupancy heatmap, rendered side by side.

The tool reads a video, tracks people frame by frame, and writes a new video at twice the input width: the left panel shows bounding boxes, IDs and short trajectories; the right panel shows where people have been standing or walking, as a heatmap that fades over time, plus a small HUD with current occupancy, peak occupancy and the number of distinct track IDs seen.

![demo](docs/assets/demo.gif)

The demo animation is made from this tool's own output; the source footage is the same kind of public recording used for the results (see [results/README.md](results/README.md)).

## Features

- Person detection and multi-object tracking (Ultralytics YOLO, ByteTrack by default).
- Foot-point (bottom-center of the box) heatmap with Gaussian smoothing and exponential decay.
- Per-track trajectory trails (last 30 points by default).
- HUD: current occupancy, peak occupancy, total unique track IDs.
- Side-by-side output video (tracking | heatmap), written frame by frame.
- Live preview scaled to fit the screen; press `Q` to stop early (the video written so far is kept).
- File dialogs when no `--input` is given; full CLI for scripted use and headless runs (`--no-display`).
- Optional `--save-heatmap` to export the final accumulated heatmap as an image.

## How it works

For each frame, YOLO detects people and ByteTrack assigns persistent IDs. The foot point of every track is painted as a filled circle on a per-frame float mask, which is blurred and added to an accumulator that decays a little every frame. The accumulator is min-max normalized, colorized with the JET colormap and blended over the frame.

```mermaid
flowchart TD
    A["Video frame"] --> B["YOLO person detection"]
    B --> C["ByteTrack IDs<br/>(boxes, IDs, confidence)"]
    C --> S["Occupancy stats<br/>current, peak, unique IDs"]
    C --> D["Foot point (cx, y2)<br/>from the xyxy box"]
    C --> E["Trail: last N points"]
    D --> F["Circle → Gaussian blur<br/>H = decay · H + mask"]
    F --> G["Min-max normalize 0–255 → JET<br/>blend with frame"]
    G --> G2["Draw HUD"]
    S --> G2
    E --> H["Draw boxes, labels, trails"]
    G2 --> I["Side by side:<br/>tracking | heatmap"]
    H --> I
    I --> J["Output video + live preview"]
```

### Architecture

`cli.py` parses the arguments into a `Config` (`config.py`; `dialogs.py` supplies file dialogs and the screen size when no
`--input` is given). `pipeline.py` owns the video loop: it runs the Ultralytics tracker on each frame, updates
`OccupancyStats` (`stats.py`), `TrajectoryStore` (`trajectories.py`) and the `HeatmapAccumulator` (`heatmap.py`), draws both
panels with `rendering.py`, writes the side-by-side frame, and shows the preview scaled by `layout.py`. `paths.py` refuses
outputs that would overwrite the input. Everything except the tracker, OpenCV drawing and the heatmap arrays is standard
library only, so the logic is tested with a fake model, capture and writer.

Details, formulas and tuning tips: [docs/how-it-works.md](docs/how-it-works.md).

## Installation

Linux / macOS (bash):

```bash
git clone https://github.com/karemdm/crowd-heatmap-analytics.git
cd crowd-heatmap-analytics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # optional: installs the `crowd-heatmap` command
```

Windows (PowerShell):

```powershell
git clone https://github.com/karemdm/crowd-heatmap-analytics.git
cd crowd-heatmap-analytics
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .            # optional: installs the `crowd-heatmap` command
```

Windows (cmd):

```bat
git clone https://github.com/karemdm/crowd-heatmap-analytics.git
cd crowd-heatmap-analytics
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pip install -e .
```

If PowerShell refuses to run the activation script, allow it for the current session with `Set-ExecutionPolicy -Scope Process RemoteSigned`.

Requires Python 3.9+. A CUDA GPU is strongly recommended: the default model (`yolo26x.pt`) at `imgsz 1920` is slow on CPU. For GPU inference, install a CUDA build of PyTorch first, following the instructions on pytorch.org, then install the requirements. Tkinter (bundled with most Python installers) is needed only for the file dialogs and screen-size detection.

## Results

Example outputs produced by this project (H.264, 1920 px wide, 15 FPS, no audio):

| File | Content |
|---|---|
| [`results/abbey_road_heatmap.mp4`](results/abbey_road_heatmap.mp4) | Pedestrian crossing at night: tracking (left) and accumulated heatmap with occupancy statistics (right). |
| [`results/abbey_road_day_heatmap.mp4`](results/abbey_road_day_heatmap.mp4) | The same crossing by day, with more people. |
| [`results/shinjuku_heatmap.mp4`](results/shinjuku_heatmap.mp4) | Dense scramble crossing in Tokyo (up to about 100 people on screen at once). |
| [`results/street_2_heatmap.mp4`](results/street_2_heatmap.mp4) | Street scene: tracking and heatmap side by side. |
| [`results/street_3_heatmap.mp4`](results/street_3_heatmap.mp4) | Street scene: tracking and heatmap side by side. |

Source footage and attribution: see [results/README.md](results/README.md).

## Usage

```bash
# Interactive: choose input and output with file dialogs
crowd-heatmap

# Try it on the bundled sample clip (see samples/README.md)
crowd-heatmap -i samples/abbey_road_20s.mp4 -o outputs/abbey_road_proc.mp4 --no-display

# Scripted
crowd-heatmap --input data/mall.mp4 --output outputs/mall_proc.mp4

# Lighter model, shipped in weights/
crowd-heatmap -i data/mall.mp4 --model weights/yolo26m.pt --imgsz 1280

# Headless, also export the final heatmap image
crowd-heatmap -i data/mall.mp4 -o outputs/mall_proc.mp4 --no-display --save-heatmap outputs/mall_heat.png

# Equivalent module form
python -m crowd_heatmap --help
```

Without `--input`, an open dialog asks for the video and a save dialog proposes `<name>_proc<ext>` next to it. With `--input` but no `--output`, that same default path is used without a dialog.

## Parameters

| Name | Default | Description |
|------|---------|-------------|
| `--input`, `-i` | (dialog) | Input video. If omitted, file dialogs open. |
| `--output`, `-o` | `<name>_proc<ext>` | Output video path. |
| `--model` | `yolo26x.pt` | Ultralytics weights path or official name (auto-downloaded if missing). |
| `--conf` | `0.10` | Detection confidence threshold (low, to keep small or distant people). |
| `--imgsz` | `1920` | Inference image size. |
| `--tracker` | `bytetrack.yaml` | Ultralytics tracker config (`botsort.yaml` also works). |
| `--decay` | `0.995` | Decay of accumulated heat per frame at 30 FPS (reference). At another FPS the per-frame factor is `decay ** (30 / fps)`, so the half-life in seconds is the same: `0.995` halves in about 4.6 s. |
| `--intensity` | `3.5` | Value painted inside each foot-point circle (> 0). It has no visible effect on the video or the saved image, because the display is min-max normalized (see docs). |
| `--radius` | `18` | Foot-point circle radius in pixels, tuned for 1920-px-wide input (see [resolution scaling](docs/how-it-works.md#resolution-scaling)). |
| `--blur` | `35` | Gaussian kernel size in pixels (odd), tuned for 1920-px-wide input; scale it with `--radius`. |
| `--alpha` | `0.6` | Weight of the original frame in the blend; the colormap gets `1 - alpha`. |
| `--trail` | `30` | Trajectory length (points) per track. |
| `--save-heatmap` | off | Save the final accumulated heatmap (JET-colored, no frame underneath) to this image path. |
| `--no-display` | off | Do not open the preview window. |
| `--verbose`, `-v` | off | Debug logging. |
| `--version` | | Print the version and exit. |

The output video and the `--save-heatmap` image must not be the input file (or each other); such a call is refused before anything is written. The exit code is 0 on success, 1 for runtime errors (unreadable input, no frames processed, bad output) and 2 for invalid arguments.

Out-of-range values (`--conf`, `--decay` or `--alpha` outside `[0, 1]`, `--intensity` not a finite number `> 0`, `--radius < 0`, `--trail < 1`, `--imgsz < 1`, an even or non-positive `--blur`) are rejected before processing starts.

## Output

- **Video**: same FPS and height as the input (30 FPS if the file carries no FPS metadata), width x2, `mp4v` codec. Left panel "ORIGINAL TRACKING": green boxes, `ID: n (conf)` labels, yellow trails. Right panel "SPATIAL HEATMAP": colorized heatmap blended over the frame and the HUD (Current Occupancy, Peak Occupancy, Total Unique People). Frames are written continuously, so an early stop with `Q` or Ctrl+C leaves a valid partial video.
- **Preview window** (unless `--no-display`): the same frame, downscaled to fit within 90 % of the screen width and 85 % of the screen height; never upscaled.
- **Heatmap image** (only with `--save-heatmap`): the accumulator at the last processed frame, min-max normalized and JET-colorized, at the input resolution. Because of the decay, it reflects recent activity more than early activity.

## Project structure

```
crowd-heatmap-analytics/
  README.md
  LICENSE
  .gitignore
  requirements.txt
  pyproject.toml
  docs/
    how-it-works.md
    assets/demo.gif         # demo animation used above
  samples/
    README.md               # source of the sample clip
    abbey_road_20s.mp4      # short input clips to try the tool
    abbey_road_day_20s.mp4
    shinjuku_20s.mp4
  weights/
    README.md
    yolo26m.pt              # lighter model (yolo26x.pt is auto-downloaded)
  results/
    README.md               # description and source of the example videos
    *_heatmap.mp4           # example outputs
  src/crowd_heatmap/
    __init__.py
    __main__.py             # python -m crowd_heatmap
    cli.py                  # argparse entry point (crowd-heatmap)
    config.py               # Config dataclass with defaults
    dialogs.py              # Tkinter file dialogs, screen size
    pipeline.py             # video loop: track -> heat -> render -> write
    heatmap.py              # HeatmapAccumulator (numpy/OpenCV)
    paths.py                # refuses outputs that would overwrite the input (stdlib)
    rendering.py            # boxes, trails, HUD, titles, side-by-side, resize
    layout.py               # fit-to-screen scale ratio (stdlib)
    stats.py                # OccupancyStats (stdlib)
    trajectories.py         # TrajectoryStore (stdlib)
  tests/
    test_cli.py  test_heatmap.py  test_layout.py  test_paths.py
    test_pipeline_helpers.py  test_pipeline_run.py  test_rendering.py  test_stats.py
    test_trajectories.py
```

Tests use synthetic data only (no model weights, no video files; the tracking loop is exercised with a fake model, capture and writer): `pip install pytest` and run `pytest` from the repository root (`pyproject.toml` puts `src` on the path).

## Limitations

- **"Total Unique People" counts tracker IDs, not people.** Every ID switch (occlusion, leaving and re-entering the frame, missed detections) creates a new ID and inflates the count. Treat it as an upper bound, not a head count. In the dense Shinjuku example it reaches several hundred IDs in 20 s while at most about 100 people are on screen.
- Current and peak occupancy count only tracked detections in the frame; missed or occluded people are not counted, and false positives (a low `--conf` of 0.10 raises their likelihood) are.
- The heatmap is in image coordinates. There is no perspective correction, so people near the camera cover more pixels than distant ones, and the heat is not comparable across camera views.
- Min-max normalization is per frame: colors are relative to the current maximum, not an absolute density scale, and one very busy spot can wash out the rest.
- With decay 0.995, heat halves in about 4.6 s (138 frames at 30 FPS; the decay is rescaled to the video FPS), so the map shows recent activity, not a whole-video total.
- `--conf` only lowers the threshold for matching existing tracks. With the stock ByteTrack settings (`new_track_thresh: 0.25`) a person never seen above 0.25 does not start a track, so it appears in neither the heatmap nor the counts.
- `--decay` is defined at 30 FPS and rescaled to the video FPS, so the half-life in seconds is the same at any frame rate. `--radius`, `--blur` and the HUD font are in pixels and do not scale with the resolution: the defaults are tuned for 1920-px-wide input, so scale `--radius` and `--blur` by `width / 1920` for other sizes (see [resolution scaling](docs/how-it-works.md#resolution-scaling)).
- Foot point = bottom-center of the box; partially visible people (cut off at the bottom, sitting, occluded legs) are placed inaccurately.
- Trails of IDs not seen for 300 consecutive frames (`Config.trail_max_age`, not a CLI option) are dropped from memory. This is well above ByteTrack's default lost-track buffer of 30 frames, so it does not change what is drawn. The set of seen IDs behind "Total Unique People" is kept for the whole run (one integer per ID).
- Processing is offline and not real-time with the default model and image size on most hardware.
- No result of this tool has been validated against ground truth; outputs are visual analytics aids, not measurements.

## Models & credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLO26 weights, tracking API): AGPL-3.0. See [weights/README.md](weights/README.md).
- ByteTrack (Zhang et al., 2022): tracker algorithm, used through the Ultralytics implementation (the original ByteTrack code is MIT-licensed).
- Model trained on the COCO dataset; only class 0 (`person`) is used.
- [OpenCV](https://opencv.org/) (Apache-2.0), [NumPy](https://numpy.org/) (BSD-3-Clause).

## License

AGPL-3.0, because the project depends on Ultralytics, which is AGPL-3.0. See [LICENSE](LICENSE).
