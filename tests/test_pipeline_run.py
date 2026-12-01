"""Tests for ``process_video`` with a fake model, capture and writer (no real video)."""

import sys
import types

import cv2
import numpy as np
import pytest

from crowd_heatmap import pipeline
from crowd_heatmap.config import Config
from test_pipeline_helpers import _Boxes, _Result

W, H = 64, 48


class FakeCapture:
    """Stand-in for ``cv2.VideoCapture`` serving flat gray frames."""

    instances = []

    def __init__(self, path, n_frames=3, opened=True, size=(W, H), fps=10.0):
        self.n_frames, self.opened, self.size, self.fps = n_frames, opened, size, fps
        self.released = False
        self.reads = 0
        FakeCapture.instances.append(self)

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.size[0],
                cv2.CAP_PROP_FRAME_HEIGHT: self.size[1],
                cv2.CAP_PROP_FPS: self.fps}[prop]

    def read(self):
        if self.reads >= self.n_frames:
            return False, None
        self.reads += 1
        return True, np.full((self.size[1], self.size[0], 3), 100, np.uint8)

    def release(self):
        self.released = True


class FakeWriter:
    """Stand-in for ``cv2.VideoWriter`` recording what is written."""

    instances = []

    def __init__(self, path, fourcc, fps, size, opened=True):
        self.size, self.opened, self.released = size, opened, False
        self.frames = []
        FakeWriter.instances.append(self)

    def isOpened(self):
        return self.opened

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


class FakeYOLO:
    """Stand-in for ``ultralytics.YOLO`` returning one tracked person per frame."""

    def __init__(self, name):
        self.name = name

    def track(self, frame, **kwargs):
        return [_Result(_Boxes([[10, 5, 30, 40]], [7], [0.9]))]


@pytest.fixture
def fakes(monkeypatch):
    FakeCapture.instances, FakeWriter.instances = [], []
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(pipeline.cv2, "VideoWriter", FakeWriter)


def _cfg(**kw):
    return Config(display=False, radius=3, blur=5, **kw)


def _capture_factory(monkeypatch, **kwargs):
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda p: FakeCapture(p, **kwargs))


def test_process_video_writes_side_by_side_frames(fakes, tmp_path):
    n = pipeline.process_video("in.mp4", str(tmp_path / "out.mp4"), _cfg())
    writer, cap = FakeWriter.instances[0], FakeCapture.instances[0]
    assert n == 3 and len(writer.frames) == 3
    assert writer.frames[0].shape == (H, W * 2, 3)
    assert writer.size == (W * 2, H)
    assert cap.released and writer.released


def test_single_frame_video(fakes, monkeypatch, tmp_path):
    _capture_factory(monkeypatch, n_frames=1)
    assert pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg()) == 1


def test_zero_frames_returns_zero_and_skips_heatmap_image(fakes, monkeypatch, tmp_path):
    _capture_factory(monkeypatch, n_frames=0)
    heat = tmp_path / "h.png"
    assert pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"),
                                  _cfg(save_heatmap=str(heat))) == 0
    assert not heat.exists()


def test_save_heatmap_is_written(fakes, tmp_path):
    heat = tmp_path / "h.png"
    pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg(save_heatmap=str(heat)))
    assert heat.stat().st_size > 0


def test_unopenable_input_raises_and_releases(fakes, monkeypatch, tmp_path):
    _capture_factory(monkeypatch, opened=False)
    with pytest.raises(ValueError, match="Unable to open"):
        pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg())
    assert FakeCapture.instances[0].released
    assert not FakeWriter.instances


def test_zero_frame_size_raises(fakes, monkeypatch, tmp_path):
    _capture_factory(monkeypatch, size=(0, 0))
    with pytest.raises(ValueError, match="frame size"):
        pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg())
    assert FakeCapture.instances[0].released


def test_bad_config_releases_capture_and_creates_no_writer(fakes, tmp_path):
    with pytest.raises(ValueError):
        pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg(trail=0))
    assert FakeCapture.instances[0].released
    assert not FakeWriter.instances


def test_writer_failure_raises_and_releases(fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline.cv2, "VideoWriter",
                        lambda *a: FakeWriter(*a, opened=False))
    with pytest.raises(RuntimeError, match="VideoWriter"):
        pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg())
    assert FakeCapture.instances[0].released and FakeWriter.instances[0].released


def test_unknown_fps_falls_back_to_30(fakes, monkeypatch, tmp_path):
    seen = []
    real = pipeline.HeatmapAccumulator
    monkeypatch.setattr(pipeline, "HeatmapAccumulator",
                        lambda *a: seen.append(a[-1]) or real(*a))
    _capture_factory(monkeypatch, fps=float("nan"))
    pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg())
    assert seen == [pipeline.FALLBACK_FPS]


def test_frames_of_other_size_are_resized(fakes, monkeypatch, tmp_path):
    class Odd(FakeCapture):
        def read(self):
            ok, frame = super().read()
            return ok, None if frame is None else cv2.resize(frame, (30, 20))

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda p: Odd(p))
    pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), _cfg())
    assert FakeWriter.instances[0].frames[0].shape == (H, W * 2, 3)


def test_preview_failure_does_not_abort_the_run(fakes, monkeypatch, tmp_path):
    def boom(*args):
        raise cv2.error("no GUI")

    monkeypatch.setattr(pipeline, "get_screen_resolution", lambda: None)
    monkeypatch.setattr(pipeline.cv2, "imshow", boom)
    monkeypatch.setattr(pipeline.cv2, "destroyAllWindows", boom)
    cfg = Config(display=True, radius=3, blur=5)
    assert pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), cfg) == 3


def test_q_stops_the_run_early(fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "get_screen_resolution", lambda: None)
    monkeypatch.setattr(pipeline.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(pipeline.cv2, "waitKey", lambda ms: ord("q"))
    monkeypatch.setattr(pipeline.cv2, "destroyAllWindows", lambda: None)
    cfg = Config(display=True, radius=3, blur=5)
    assert pipeline.process_video("in.mp4", str(tmp_path / "o.mp4"), cfg) == 1


def test_display_ratio(monkeypatch):
    monkeypatch.setattr(pipeline, "get_screen_resolution", lambda: None)
    assert pipeline._display_ratio(Config(), 4000, 2000) == 1.0
    monkeypatch.setattr(pipeline, "get_screen_resolution", lambda: (1000, 1000))
    assert pipeline._display_ratio(Config(), 2000, 500) == pytest.approx(0.45)
