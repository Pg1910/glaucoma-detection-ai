"""End-to-end checks on the real weights. Skipped when they are not installed."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from glaucfusion import config as C

pytestmark = pytest.mark.skipif(
    not (C.MODEL_DIR / "calibration.json").exists() or not (C.ROOT / "samples" / "samples.json").exists(),
    reason="trained weights or demo photographs are missing",
)


@pytest.fixture(scope="module")
def engine():
    from glaucfusion.inference.engine import Engine

    return Engine()


@pytest.fixture(scope="module")
def photo():
    s = json.loads((C.ROOT / "samples" / "samples.json").read_text())[0]
    return cv2.imread(str(C.ROOT / "samples" / s["file"]))


def encode(img, ext=".png"):
    return cv2.imencode(ext, img)[1].tobytes()


def test_result_is_complete_and_repeatable(engine, photo):
    a, b = engine.analyse(encode(photo), "OD"), engine.analyse(encode(photo), "OD")
    json.dumps(a, allow_nan=False)
    assert a["nerve"] and set(a["heatmaps"]) == {"global", "local"}
    assert a["risk"]["score"] == pytest.approx(b["risk"]["score"], abs=1e-3)
    assert sum(x["weight"] for x in a["risk"]["branches"]) == pytest.approx(1, abs=0.01)


def test_border_size_and_format_do_not_change_the_reading(engine, photo):
    base = engine.analyse(encode(photo))
    padded = engine.analyse(encode(cv2.copyMakeBorder(photo, 60, 60, 200, 200, cv2.BORDER_CONSTANT)))
    small = engine.analyse(encode(cv2.resize(photo, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), ".jpg"))
    for other in (padded, small):
        assert other["nerve"]["metrics"]["vcdr"] == pytest.approx(base["nerve"]["metrics"]["vcdr"], abs=0.06)
        assert other["risk"]["score"] == pytest.approx(base["risk"]["score"], abs=0.12)


def test_eye_only_names_the_sides(engine, photo):
    a, b = engine.analyse(encode(photo), "OD"), engine.analyse(encode(photo), "OS")
    assert a["risk"]["score"] == pytest.approx(b["risk"]["score"], abs=1e-3)


@pytest.mark.parametrize("kind", ["noise", "black", "grey", "blurred"])
def test_unusable_images_get_no_score(engine, photo, kind):
    img = {
        "noise": lambda: np.random.default_rng(0).integers(0, 255, (700, 700, 3), np.uint8),
        "black": lambda: np.zeros((700, 700, 3), np.uint8),
        "grey": lambda: np.full((700, 700, 3), 128, np.uint8),
        "blurred": lambda: cv2.GaussianBlur(photo, (0, 0), photo.shape[1] / 40),
    }[kind]()
    r = engine.analyse(encode(img))
    assert r["risk"] is None and r["decision"]["code"] == "ungradable" and r["decision"]["reasons"]


def test_unreadable_files_are_refused(engine):
    from glaucfusion.inference.engine import ImageRejected

    for data in (b"", b"hello", encode(np.zeros((90, 90, 3), np.uint8))):
        with pytest.raises(ImageRejected):
            engine.analyse(data)


def test_networks_run_on_one_thread_whoever_asks(engine, photo, monkeypatch):
    """A new thread costs seconds on the GPU, so requests must not bring their own."""
    seen, segment, classify = [], engine.segmenter, engine._classify
    monkeypatch.setattr(engine, "segmenter", lambda x: (seen.append(threading.get_ident()), segment(x))[1])
    monkeypatch.setattr(engine, "_classify", lambda *a: (seen.append(threading.get_ident()), classify(*a))[1])
    with ThreadPoolExecutor(3) as pool:
        scores = [r["risk"]["score"] for r in pool.map(engine.analyse, [encode(photo)] * 3)]
    assert len(seen) == 6 and len(set(seen)) == 1 and threading.get_ident() not in seen
    assert len(set(scores)) == 1
