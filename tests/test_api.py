"""API behaviour with a stand-in engine, so no weights or GPU are needed."""

import base64
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from glaucfusion.api.app import create_app
from glaucfusion.inference.engine import ImageRejected


def _url(value=90, size=64):
    ok, b = cv2.imencode(".jpg", np.full((size, size, 3), value, np.uint8))
    return "data:image/jpeg;base64," + base64.b64encode(b).decode()


class FakeEngine:
    def __init__(self):
        self.calls = []

    def info(self):
        return {"version": "test", "device": "CPU", "models": ["fusion"], "threshold": 0.4, "target_sensitivity": 0.9}

    def analyse(self, data, eye=None, prevalence=0.5):
        self.calls.append((eye, prevalence))
        if data == b"not an image":
            raise ImageRejected("This file is not a readable image.")
        if data == b"blurred":
            r = self.analyse(b"image", eye, prevalence)
            return r | {
                "risk": None,
                "decision": {"code": "ungradable", "title": "Retake the photograph", "reasons": ["The image is out of focus"]},
            }
        if data == b"boom":
            raise RuntimeError("secret internal detail")
        ring = [[0.5 + 0.2 * np.cos(t), 0.5 + 0.2 * np.sin(t)] for t in np.linspace(0, 6.2, 30)]
        m = {"vcdr": 0.71, "hcdr": 0.65, "acdr": 0.48, "rim_inferior": 0.08, "rim_superior": 0.12, "min_rim": 0.04}
        return {
            "version": "test",
            "sha256": "ab" * 32,
            "source": {"width": 640, "height": 640},
            "eye": eye,
            "quality": {"status": "good", "score": 91.0, "features": {}, "issues": []},
            "fundus": _url(),
            "nerve": {
                "image": _url(150),
                "metrics": m,
                "confidence": 0.9,
                "box": {"x": 0.3, "y": 0.3, "size": 0.3},
                "disc": ring,
                "cup": ring,
                "disc_full": ring,
                "cup_full": ring,
                "rim": [],
            },
            "risk": {
                "score": 0.82,
                "at_prevalence": 0.5,
                "prevalence": prevalence,
                "threshold": 0.4,
                "above_threshold": True,
                "limits": [0.3, 0.6],
                "model_spread": None,
                "branches": [{"name": "global", "probability": 0.8, "weight": 0.5, "used": True}],
            },
            "heatmaps": {},
            "decision": {"code": "refer", "title": "Glaucoma suspected", "reasons": []},
            "timing_ms": {"total": 5},
        }


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(FakeEngine(), tmp_path / "db.sqlite3"), raise_server_exceptions=False) as c:
        yield c


def post(c, data=b"image", **form):
    return c.post("/api/analyses", files={"file": ("eye.png", io.BytesIO(data), "image/png")}, data=form)


def test_case_lifecycle(client):
    r = post(client, eye="OD", label="Patient 7", prevalence="0.2")
    assert r.status_code == 201
    case = r.json()
    assert case["label"] == "Patient 7" and case["eye"] == "OD"
    row = client.get("/api/analyses").json()[0]
    assert row["id"] == case["id"] and row["decision"] == "refer" and row["vcdr"] == 0.71
    assert client.get(f"/api/analyses/{case['id']}").json()["risk"]["score"] == 0.82
    assert client.delete(f"/api/analyses/{case['id']}").status_code == 204
    assert client.get(f"/api/analyses/{case['id']}").status_code == 404
    assert client.delete(f"/api/analyses/{case['id']}").status_code == 404


def test_label_defaults_to_the_file_name(client):
    assert post(client).json()["label"] == "eye.png"


@pytest.mark.parametrize("form", [{"eye": "LEFT"}, {"prevalence": "0"}, {"prevalence": "1.5"}, {"label": "x" * 81}])
def test_bad_fields_are_refused(client, form):
    assert post(client, **form).status_code == 422


def test_unreadable_and_empty_files_get_a_clear_message(client):
    r = post(client, b"not an image")
    assert r.status_code == 422 and "readable" in r.json()["detail"]
    assert post(client, b"").status_code == 422


def test_oversized_file_is_refused(client, monkeypatch):
    monkeypatch.setattr("glaucfusion.api.app.MAX_BYTES", 10)
    assert post(client, b"x" * 11).status_code == 413


def test_internal_errors_do_not_leak(client):
    r = post(client, b"boom")
    assert r.status_code == 500 and "secret" not in r.text


def test_refused_photograph_has_no_score_or_measurement(client):
    case = post(client, b"blurred").json()
    row = client.get("/api/analyses").json()[0]
    assert row["score"] is None and row["vcdr"] is None
    assert client.get(f"/api/analyses/{case['id']}/report.pdf").content.startswith(b"%PDF")


def test_pdf_report(client):
    case = post(client, label="Ünïcode – 病人 <b>").json()
    r = client.get(f"/api/analyses/{case['id']}/report.pdf")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert r.content.count(b"/Subtype /Image") == 2


def test_other_websites_cannot_use_the_server(client):
    assert client.post("/api/analyses", files={"file": ("a.png", b"x")}, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert client.get("/api/analyses", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/analyses").json() == []


def test_pages_and_security_headers(client):
    r = client.get("/evidence")
    assert r.status_code == 200 and "<title>GlaucFusion</title>" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/api/unknown").status_code == 404
    assert client.get("/api/health").json()["status"] == "ready"
    assert (
        client.get("/static/../glaucfusion/config.py").text.startswith("<!doctype html>")
        or client.get("/static/../glaucfusion/config.py").status_code == 404
    )


def test_demo_cases_keep_their_diagnosis_but_never_list_it(client):
    listed = client.get("/api/samples").json()
    if not listed:
        pytest.skip("no demo photographs in this checkout")
    assert all(set(s) == {"id", "source", "eye", "thumb"} for s in listed)
    assert client.get(listed[0]["thumb"]).headers["content-type"] == "image/jpeg"
    case = client.post(f"/api/samples/{listed[0]['id']}/analyses").json()
    assert client.get(f"/api/analyses/{case['id']}").json()["truth"]["label"] in (0, 1)
