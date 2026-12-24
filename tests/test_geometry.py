import cv2
import numpy as np
import pytest

from glaucfusion.data.preprocess import Box, crop, fov_box, paste, roi_box
from glaucfusion.inference import morphology as mo


def ellipse(cx, cy, rx, ry, size=256):
    return cv2.ellipse(np.zeros((size, size), np.uint8), (cx, cy), (rx, ry), 0, 0, 360, 1, -1)


def retina(w=900, h=700, r=300, value=140):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), r, (value, value // 2, value // 4), -1)
    return img


def test_fov_box_finds_the_retina():
    b = fov_box(retina())
    assert abs(b.size - 601) < 15
    assert abs(b.x + b.size / 2 - 450) < 5 and abs(b.y + b.size / 2 - 350) < 5


def test_fov_box_keeps_borderless_images_whole():
    img = np.full((400, 400, 3), 120, np.uint8)
    b = fov_box(img)
    assert abs(b.size - 400) < 12


def test_crop_pads_outside_the_image():
    img = np.full((100, 100, 3), 200, np.uint8)
    out = crop(img, Box(-50, -50, 100))
    assert out[:50, :50].max() == 0 and out[60:, 60:].min() == 200


def test_crop_and_paste_are_inverse():
    m = ellipse(130, 120, 30, 40)
    box = roi_box(m)
    back = paste(crop(m, box), box, m.shape, cv2.INTER_NEAREST)
    assert (back == m).all()


def test_roi_box_is_centred_and_scaled():
    b = roi_box(ellipse(100, 140, 20, 30), 2.0)
    assert abs(b.size - 122) <= 1
    assert abs(b.x + b.size / 2 - 100) <= 1 and abs(b.y + b.size / 2 - 140) <= 1
    assert roi_box(np.zeros((10, 10))) is None


@pytest.mark.parametrize("ratio", [0.3, 0.5, 0.8])
def test_vertical_cdr_of_known_ellipses(ratio):
    disc = ellipse(128, 128, 50, 60)
    cup = ellipse(128, 128, int(50 * ratio), int(60 * ratio))
    m = mo.measure(disc, cup)
    assert m.valid
    assert m.vcdr == pytest.approx(ratio, abs=0.02)
    assert m.acdr == pytest.approx(ratio**2, abs=0.03)
    assert m.rim_inferior == pytest.approx(m.rim_superior, abs=0.02)


def test_inferior_notch_is_found():
    m = mo.measure(ellipse(128, 128, 60, 60), ellipse(128, 145, 30, 38), nasal_on_right=True)
    assert m.rim_inferior < m.rim_superior
    assert m.isnt_ok is False
    assert abs(m.min_rim_angle - 270) < 25


def test_nasal_and_temporal_swap_with_the_eye():
    disc, cup = ellipse(128, 128, 60, 60), ellipse(110, 128, 25, 30)
    a, b = mo.measure(disc, cup, True), mo.measure(disc, cup, False)
    assert a.rim_nasal == b.rim_temporal and a.rim_temporal == b.rim_nasal
    assert mo.measure(disc, cup).isnt_ok is None


def test_empty_disc_is_invalid_and_gives_zero_features():
    z = np.zeros((64, 64), np.uint8)
    m = mo.measure(z, z)
    assert not m.valid and m.to_dict()["vcdr"] is None
    assert (mo.feature_vector(m) == 0).all()


def test_no_cup_is_a_valid_healthy_disc():
    m = mo.measure(ellipse(128, 128, 50, 50), np.zeros((256, 256), np.uint8))
    assert m.valid and m.vcdr == 0 and np.isfinite(mo.feature_vector(m)).all()


def test_clean_masks_keeps_cup_inside_one_disc():
    disc = ellipse(100, 100, 40, 40) | ellipse(220, 220, 8, 8)
    d, c = mo.clean_masks(disc, ellipse(125, 100, 30, 30))
    assert d[220, 220] == 0
    assert ((c == 1) & (d == 0)).sum() == 0
