import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

import fire.runtime as runtime
from fire.alerts.telegram import timing
from fire.run_live import FIRE


class NoFire:
    def __init__(self, *a, **kw):
        pass

    def detect_fire(self, frame):
        return []


@pytest.fixture
def rt(tmp_path, monkeypatch):
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(100):
        w.write(np.full((120, 160, 3), i, np.uint8))
    w.release()
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"camera": {"name": "test", "url": str(video)}}), encoding="utf-8")
    monkeypatch.setattr(runtime, "SETTINGS", settings)
    monkeypatch.setattr(runtime, "FireDetector", NoFire)
    monkeypatch.setattr(runtime, "FIRE", tmp_path)
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    r = runtime.Runtime(yaml.safe_load((FIRE / "config.yaml").read_text(encoding="utf-8")), use_qwen=False,
                        log=lambda m: None)
    yield r
    r.stop()


def test_saved_video_file_waits_for_play(rt):
    rt.start()                                              # app start / deploy / camera saved
    assert not rt.running and rt.status()["state"] == "ready" and rt.status()["file"]
    rt.start(play=True)                                     # the Play button
    assert rt.running
    time.sleep(0.5)
    assert rt.status()["state"] in ("connecting", "ok")


def test_timing_line():
    ev = SimpleNamespace(first_seen_t=18.2, t=21.4, trigger_time=100.0)
    assert timing(ev, now=104.5) == "⏱ YOLO 0:18.2 → alert 0:21.4 (+3.2 s) · sent +4.5 s"
    assert timing(SimpleNamespace(first_seen_t=None)) == ""


def test_timing_line_with_early_note():
    ev = SimpleNamespace(first_seen_t=8.4, early_t=10.0, t=18.4, trigger_time=100.0)
    assert timing(ev, now=101.0, kind="early") == "⏱ YOLO 0:08.4 → note 0:10.0 (+1.6 s) · sent +1.0 s"
    assert timing(ev, now=105.2) == "⏱ YOLO 0:08.4 → note 0:10.0 → alert 0:18.4 (+10.0 s) · sent +5.2 s"


def test_selected_test_recording_replaces_the_camera_until_a_restart(rt, tmp_path):
    (tmp_path / "rec.mp4").write_bytes((tmp_path / "v.mp4").read_bytes())
    rt.selected_video = "rec.mp4"                           # Live page picker
    rt.start()
    st = rt.status()
    assert st["state"] == "ready" and st["file"] and rt.camera_name == "rec"     # waits for Play, named by its title
    assert st["duration_s"] == pytest.approx(10, abs=0.5) and st["t"] == 0
    rt.selected_video = ""                                  # picker: back to the camera
    rt.start()
    assert rt.camera_name == "test" and rt.source.endswith("v.mp4")


def test_recording_duration_and_catalog_title():
    assert runtime.video_duration("does_not_exist.mp4") == 0.0
    assert runtime.recording_title("utaxi_fire_20261013").startswith("Night fire test")
    assert runtime.recording_title("something_else") == "something_else"
