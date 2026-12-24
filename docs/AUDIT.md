# Audit of the original GlaucFusion repository

Audited: `Pg1910/glaucoma-detection-ai`, a complete clone including its Git LFS weights.
Everything below was checked by reading the code, the notebooks' saved outputs and the
data itself. Measured numbers have a file in `artifacts/metrics/`.

## 1. Results that do not hold

| Finding | Evidence |
|---|---|
| The segmentation-aware model performs at chance on the held-out test set | The notebook's own saved output: AUC 0.498, accuracy 26%, 277 of 353 healthy eyes called glaucoma (n = 385). The paper reports only the 84% validation accuracy. |
| REFUGE labels are wrong | All 400 validation (`V*`) and 400 test (`T*`) images were labelled glaucoma. Officially 360 of the 400 validation images are healthy. The real glaucoma files (`g*`) were dropped. |
| The 98% REFUGE model learned the camera, not the disease | With those labels, "glaucoma" means "from the validation or test split", and those splits were taken with a different camera from the training split. |
| Test images were also training images | The healthy test images (`n####`) carry the names of REFUGE training normals. |
| Validation shares patients with training | HYGD was split by image. 85% of the validation photographs show a patient who is also in training, which explains the stored 99.3% accuracy. |
| AIROGS-light has copies across its own splits | 184 of 770 test images have a near-identical copy in training, among them 45% of the test glaucoma eyes. |
| The U-Net was scored on its own training images | Trained on 50 Drishti-GS images and evaluated on the same 50; the paper describes an 80/20 split. |

## 2. Code that cannot run or gives wrong answers

- `app.py` imports `src.*` modules that are not in the repository and opens weight files under names that do not exist.
- `requirements.txt` lists `pytorch`, which is not the PyPI package, and omits `transformers`, `opencv-python` and `pandas`.
- Images reach the models in BGR order although they were trained on RGB.
- EoMT was trained with mean and standard deviation 0.5 and is run with ImageNet statistics.
- The DINOv2 heads are attached to the stock backbone. The fine-tuned backbones saved in the checkpoints are never loaded.
- Three of the four heads were trained on L2-normalised features; the app does not normalise.
- Checkpoint keys (`1.weight`) do not match the module that loads them (`fc.1.weight`).
- The dataset router was trained without input normalisation, is run with it, and its output never routes anything.
- The combined CSV that the fusion notebook reads is never created by any code.

## 3. Claims the code does not support

- **"Segmentation-aware."** The classifier receives RGB only. The masks are used for pictures.
- **Uncertainty weighting.** The paper's weight `1 - |P - 0.5|` is largest for the least certain model, the opposite of its description. The code uses a different formula.
- **"Shared backbone, four heads."** There are four separate backbones, each with one linear layer.
- **Dataset figures.** HYGD is called HYRD and given 786 images; it has 747 from 288 patients. "EyePACS, 71,054 images" is AIROGS-light, of which 7,885 images were used.

## 4. Missing for a clinical research claim

No external test set, patient-level split, confidence intervals, calibration, operating
point fixed in advance, image quality check, way to abstain, or automated tests.

## What the rebuild does about each

| Problem | Now |
|---|---|
| Wrong labels | Labels come from each dataset's official source. Conflicting copies are excluded. |
| Leakage | Near-duplicates are found by comparing vessel patterns and removed; splits are by patient. |
| Shortcut learning | Each source contributes glaucoma and healthy eyes at the same rate, so the source says nothing about the answer. |
| No external evidence | Four external collections are never used to fit the model, its calibration or its threshold. |
| Segmentation unused | Disc and cup maps enter the optic-nerve branch, and the measured ratios enter the fusion. The ablations in [RESULTS.md](RESULTS.md) test each part, and show no clear gain from combining them on held-out data. |
| Overconfidence | Scores are calibrated, the threshold is fixed on validation, and borderline eyes are labelled uncertain. |
| Bad photographs | A quality gate rejects or flags them before any model runs. |
| Training and serving differ | One preprocessing module serves both. |
| Cannot run | One command starts it; weights, tests and API are included. |
