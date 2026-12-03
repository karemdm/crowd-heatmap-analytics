# Samples

| File | Content |
|---|---|
| `abbey_road_20s.mp4` | 20 s of the Abbey Road zebra crossing in London at night (1920×1080, 30 FPS, no audio): pedestrians crossing and standing on the pavement. |
| `abbey_road_day_20s.mp4` | 20 s of the same crossing by day, with more people (1920×1080, 30 FPS, no audio). |
| `shinjuku_20s.mp4` | 20 s of a scramble crossing in Shinjuku, Tokyo, at night while the pedestrian light is green: a dense crowd crossing in every direction (1920×1080, 30 FPS, no audio). |

## Usage

```bash
crowd-heatmap -i samples/abbey_road_20s.mp4 -o outputs/abbey_road_proc.mp4 --no-display
```

## Source capture

[`source/abbey_road_night_60s.mp4`](source/abbey_road_night_60s.mp4) is the original 60 s capture (1920×1080, 30 FPS, no audio) of the Abbey Road
crossing live webcam at night. `abbey_road_20s.mp4` is the first 20 s of that capture, cut with:

```bash
cd samples
ffmpeg -i source/abbey_road_night_60s.mp4 -t 20 -an -c:v libx264 -crf 18 abbey_road_20s.mp4
```

## Source

Captured from public live webcams on YouTube:

- `abbey_road_20s.mp4`, `abbey_road_day_20s.mp4`: Abbey Road crossing live webcam on YouTube: https://www.youtube.com/watch?v=zMCea32gpmg
- `shinjuku_20s.mp4`: Tokyo Shinjuku crossing live webcam on YouTube: https://www.youtube.com/watch?v=6dp-bvQ7RWo

The daytime Abbey Road and Shinjuku clips are 20 s cuts of the longer clips in the [directional-line-crossing-counter](https://github.com/karemdm/directional-line-crossing-counter) samples (`abbey_road_3min.mp4` from 150 s, `shinjuku_3min.mp4` from 64 s).

People appear in a public space. The clips are included only to demonstrate the tool; if you appear in one and want it
removed, please open an issue.
