"""One-page PDF report of a case."""

from __future__ import annotations

import base64
import io
from datetime import datetime

import cv2
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

INK, SOFT, LINE = HexColor("#10272B"), HexColor("#4E6468"), HexColor("#C9D5D6")
TONE = {"refer": "#A3261B", "clear": "#1B6E49", "uncertain": "#7A5200", "ungradable": "#4E6468"}
NEXT = {
    "refer": "Refer to an ophthalmologist for a full glaucoma examination, including eye pressure and visual field.",
    "clear": "No referral is suggested by this photograph alone. Continue routine eye checks.",
    "uncertain": "The model cannot decide. An ophthalmologist should read this photograph.",
    "ungradable": "Take the photograph again. No risk score was calculated.",
}
BRANCH = {"global": "Whole retina", "local": "Optic nerve", "biomarker": "Measurements"}


def _image(url: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)


def _outlined(url: str, outlines: list[tuple[list, tuple]]) -> ImageReader:
    img = _image(url)
    h, w = img.shape[:2]
    for pts, bgr in outlines:
        if pts:
            p = np.round(np.array(pts) * [w, h] * 16).astype(np.int32)
            cv2.polylines(img, [p], True, bgr, 2, cv2.LINE_AA, shift=4)
    return ImageReader(io.BytesIO(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()))


def build(case: dict) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    x, right = 20 * mm, w - 20 * mm
    c.setTitle(f"GlaucFusion report {case['id']}")

    def text(s, px, py, size=10, color=INK, bold=False, end=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.setFillColor(color)
        (c.drawRightString if end else c.drawString)(px, py, s)

    def para(s, px, top, width, size=10, color=INK) -> float:
        p = Paragraph(s, ParagraphStyle("p", fontName="Helvetica", fontSize=size, leading=size * 1.4, textColor=color))
        _, ph = p.wrap(width, 200 * mm)
        p.drawOn(c, px, top - ph)
        return top - ph

    y = h - 22 * mm
    text("GlaucFusion", x, y, 15, bold=True)
    when = datetime.fromisoformat(case["created"]).astimezone().strftime("%d %B %Y, %H:%M")
    text(when, right, y, 9, SOFT, end=True)
    y -= 6 * mm
    eye = {"OD": "Right eye", "OS": "Left eye"}.get(case.get("eye"), "Eye not stated")
    label = "".join(ch if ord(ch) < 256 else "?" for ch in case["label"])[:60]
    text(f"{label}, {eye.lower()}", x, y, 9, SOFT)
    text(f"Case {case['id']}", right, y, 9, SOFT, end=True)
    y -= 5 * mm
    c.setStrokeColor(LINE)
    c.line(x, y, right, y)
    code = case["decision"]["code"]
    y -= 13 * mm
    text(case["decision"]["title"], x, y, 22, HexColor(TONE[code]), bold=True)
    y = para(NEXT[code], x, y - 4 * mm, right - x, 11)
    for r in case["decision"]["reasons"]:
        y = para(r + ".", x, y - 1 * mm, right - x, 10, SOFT)
    y -= 6 * mm
    side = 80 * mm
    nerve = case.get("nerve") if case.get("risk") else None  # a refused photograph gets no measurements
    disc_c, cup_c = (208, 227, 127), (77, 201, 255)
    outl = [(nerve["disc_full"], disc_c), (nerve["cup_full"], cup_c)] if nerve else []
    c.drawImage(_outlined(case["fundus"], outl), x, y - side, side, side)
    if nerve:
        c.drawImage(_outlined(nerve["image"], [(nerve["disc"], disc_c), (nerve["cup"], cup_c)]), right - side, y - side, side, side)
    y -= side + 5 * mm
    text("Whole retina", x, y, 9, SOFT)
    if nerve:
        text("Optic nerve, with the disc and cup outlined", right - side, y, 9, SOFT)
    y -= 11 * mm
    top, risk, col = y, case.get("risk"), right - side
    if risk:
        text("Risk score", x, y, 11, bold=True)
        y -= 7 * mm
        rows = [
            ("Glaucoma score (0 to 100)", f"{100 * risk['score']:.0f}"),
            ("No sign of glaucoma below", f"{100 * risk['limits'][0]:.0f}"),
            ("Glaucoma suspected above", f"{100 * risk['limits'][1]:.0f}"),
            (f"Chance of glaucoma if {100 * risk['prevalence']:.0f}% of patients have it", f"{100 * risk['at_prevalence']:.0f}%"),
        ]
        rows += [(f"{BRANCH[b['name']]} branch", f"{100 * b['probability']:.0f}" if b["used"] else "not used") for b in risk["branches"]]
        for k, v in rows:
            text(k, x, y, 9, SOFT)
            text(v, x + side, y, 9, bold=True, end=True)
            y -= 5.5 * mm
    low = y
    y = top
    if nerve:
        m = nerve["metrics"]
        text("Optic nerve measurements", col, y, 11, bold=True)
        y -= 7 * mm
        f = lambda v, d=2: "not measured" if v is None else f"{v:.{d}f}"  # noqa: E731
        for k, v in [
            ("Vertical cup-to-disc ratio", f(m["vcdr"])),
            ("Horizontal cup-to-disc ratio", f(m["hcdr"])),
            ("Cup area / disc area", f(m["acdr"])),
            ("Inferior rim (fraction of disc)", f(m["rim_inferior"])),
            ("Superior rim (fraction of disc)", f(m["rim_superior"])),
            ("Thinnest rim (fraction of disc)", f(m["min_rim"])),
        ]:
            text(k, col, y, 9, SOFT)
            text(v, right, y, 9, bold=True, end=True)
            y -= 5.5 * mm
    y = min(low, y) - 4 * mm
    q = case["quality"]
    para(
        f"Image quality: {q['status']}, {q['score']:.0f} of 100. Original image: {case['source']['width']} x {case['source']['height']} pixels.",
        x,
        y,
        right - x,
        9,
        SOFT,
    )
    c.line(x, 30 * mm, right, 30 * mm)
    para(
        "Research software. Not a medical device and not a diagnosis. A clinician must confirm every result. "
        f"Model {case['version']}. Image SHA-256 {case['sha256'][:16]}.",
        x,
        27 * mm,
        right - x,
        8,
        SOFT,
    )
    c.save()
    return buf.getvalue()
