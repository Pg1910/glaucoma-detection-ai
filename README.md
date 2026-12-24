# GlaucFusion

Glaucoma screening from a single retinal photograph. It checks the photograph, finds and
measures the optic nerve, combines three readings into one calibrated score, and says so
when it is not certain.

Research software. It is not a medical device.

## Run it

Double-click `start.bat`, or:

```powershell
.venv\Scripts\python.exe -m glaucfusion.api.app --open
```

It opens at http://127.0.0.1:8700. Everything runs on this computer and works offline,
except the interactive API documentation at `/api/docs`, which loads its viewer from the web.

Cases are kept in `var/cases.sqlite3`. The server answers only to this computer unless you
start it with `--host`. It has no login, so do not expose it on a shared network.

## Install on another computer

Python 3.11 or newer. A GPU is optional.

```powershell
py -m venv .venv
```

```powershell
.venv\Scripts\pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu126
```

```powershell
.venv\Scripts\pip install -r requirements.txt
```

The trained weights are in `artifacts/models/`. They are stored with Git LFS, so run `git lfs install`
once before cloning. To skip the 3 GB of first-version checkpoints, clone with
`GIT_LFS_SKIP_SMUDGE=1` set, then run `git lfs pull --include="artifacts/models"`.

The demo patients are not in the repository, because some datasets do not allow their images to
be redistributed. After downloading the data (see "Reproduce"), run
`.venv\Scripts\python scripts/build_samples.py`. Without them, the application works the same and
hides that section.

## How it works

```
photograph
  -> crop to the retina, 512 px
  -> quality gate                        reject with a reason, or go on
  -> U-Net 1: find the disc              whole retina, 320 px
  -> U-Net 2: outline disc and cup       magnified nerve, 256 px
  -> measurements                        cup-to-disc ratios, rim thickness by direction
  -> three readings
       whole retina    DINOv2 ViT-S, 336 px
       optic nerve     DINOv2 ViT-S, 224 px, with the disc and cup maps as extra input
       measurements    small network on eight numbers
  -> learned gate weighs the readings for this eye
  -> calibration, then refer / no sign / not certain
```

## Results

Measured on four external collections that were never used for training, model selection,
calibration or fitting the threshold: [docs/RESULTS.md](docs/RESULTS.md).

Intended use, data and limits: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).
What was wrong with the first version: [docs/AUDIT.md](docs/AUDIT.md).

## Layout

| Folder | Contents |
|---|---|
| `glaucfusion/data` | Preprocessing, quality gate, dataset building with duplicate removal |
| `glaucfusion/models` | Segmentation and fusion networks |
| `glaucfusion/train` | Training loops |
| `glaucfusion/evaluation` | Metrics, calibration, abstention, reports |
| `glaucfusion/inference` | The pipeline used by the application |
| `glaucfusion/api` | REST API, case store, PDF report |
| `web` | Interface, no build step |
| `scripts` | Comparison with the first version, quality fitting, explanation test |
| `tests` | Automated tests |
| `artifacts` | Weights and measured results |
| `first_version` | The original project, unchanged: notebooks, application and checkpoints (about 3 GB, in Git LFS) |

## Reproduce

Download the four archives into `data/raw/<name>/archive.zip` and unpack each into
`data/raw/<name>/x`:

| Folder | Source |
|---|---|
| `smdg` | Kaggle `deathtrooper/multichannel-glaucoma-benchmark-dataset` |
| `airogs` | Kaggle `deathtrooper/glaucoma-dataset-eyepacs-airogs-light-v2` |
| `hygd` | PhysioNet, Hillel Yaffe Glaucoma Dataset |
| `papila` | Figshare, PAPILA |

Then run these in order. Each needs the one before it.

```powershell
.venv\Scripts\python -m glaucfusion.data.build_dataset
```

```powershell
.venv\Scripts\python -m glaucfusion.train.segmentation --stage locate
```

```powershell
.venv\Scripts\python -m glaucfusion.train.segmentation --stage roi
```

```powershell
.venv\Scripts\python scripts/fit_quality.py
```

```powershell
.venv\Scripts\python -m glaucfusion.data.prepare_rois
```

```powershell
.venv\Scripts\python -m glaucfusion.train.classifier --name fusion
```

```powershell
.venv\Scripts\python -m glaucfusion.evaluation.evaluate --predict fusion --report
```

```powershell
.venv\Scripts\python scripts/write_results.py
```

The simpler models in the results are trained the same way, with parts switched off: `--name local_only
--no-global --no-features`, `--name global_only --no-local --no-features` and `--name no_masks --no-masks`.
Score them with `--predict`, then list them after `--ablations` when writing the report. The
application uses only `fusion.pt`, `seg_locate.pt` and `seg_roi.pt`, so only those are in the repository.

Test with `.venv\Scripts\python -m pytest`.

The datasets keep their own licences and are not part of this repository. Check them
before any use beyond research.
