"""Paths and constants shared by training, evaluation and serving.

Everything that must be identical at training and inference time lives here.
Mismatched preprocessing was the main reason the first version of this project
scored at chance on its test set, so there is exactly one definition of each.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("GLAUCFUSION_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = DATA_DIR / "manifests"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
METRIC_DIR = ARTIFACT_DIR / "metrics"
FIGURE_DIR = ARTIFACT_DIR / "figures"
WEB_DIR = ROOT / "web"

SEED = 42

# Diagnosis labels that carry no signal. In G1020 even the cup-to-disc ratio drawn by its
# own graders does not separate the classes (AUC 0.52 on train and validation images; 0.82
# in ORIGA, 0.93 in REFUGE). Its outlines are used, its diagnoses are not.
UNRELIABLE_LABELS = ("G1020",)

# RGB, applied to images scaled to [0, 1].
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Stored size of the field-of-view-cropped fundus image.
FUNDUS_SIZE = 512
# Stage 1 finds the disc on the whole fundus; stage 2 segments disc and cup in a
# crop around it, where the cup covers enough pixels to be measured properly.
LOCATE_SIZE = 320
ROI_SIZE = 256
# Side of the optic-nerve crop as a multiple of the disc diameter.
ROI_DISC_MULTIPLE = 2.4
# Input sizes of the two classifier branches (multiples of the ViT patch, 14).
GLOBAL_SIZE = 336
LOCAL_SIZE = 224
