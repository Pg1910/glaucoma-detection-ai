# Model card

## Intended use

Research and demonstration of glaucoma screening from colour retinal photographs that show
the optic disc. The output supports a decision to refer. It is not a diagnosis, and it has
not been approved as a medical device anywhere.

Not intended for: children, photographs without the optic disc, wide-field or
non-colour images, monitoring one patient over time, or any use without a clinician.

## Inputs and outputs

Input: one JPEG, PNG, BMP or TIFF photograph, at least 200 pixels on its short side.

| Output | Meaning |
|---|---|
| Decision | Glaucoma suspected, no sign of glaucoma, not certain, or retake the photograph |
| Score, 0 to 100 | Calibrated chance of glaucoma where half the patients have it. The interface converts it to other settings with Bayes' rule. |
| Measurements | Cup-to-disc ratios and rim thickness, from the outlined disc and cup |
| Attention | Patches that raised the score. It explains the model, not the disease. |

"Not certain" means both answers remain plausible at a 10% error level for each class
(class-conditional split conformal prediction, fitted on validation data). That guarantee
holds for patients like those in the validation data. At a new hospital it is an estimate.

### How the threshold was set, and one caveat

One source holds 78% of the validation glaucoma, so a threshold fitted on the pooled data
mostly describes that source. Each source now counts by the square root of its size, as in
training. The rule was compared with two others on internal validation and internal test
data only.

The caveat: the first held-out evaluation used the pooled rule, and its low sensitivity
(55% on PAPILA) is what prompted the change. The fitted numbers never used held-out data,
but the sensitivity and specificity reported there are not a fully blind test. The AUC does
not depend on the threshold and is not affected.

## Data

17,433 public photographs after removing 1,886 near-duplicates and 48 pairs with conflicting labels.

| Use | Healthy | Glaucoma | Sources |
|---|---|---|---|
| Training | 8,031 | 3,099 | AIROGS-light, ODIR, ORIGA, REFUGE training, SJCHOI, FIVES, BEH, CRFO, HRF, LES-AV |
| Validation: model choice, calibration, thresholds | 1,080 | 485 | Same sources, other patients |
| Internal test | 1,434 | 549 | Same sources, other patients |
| Held out | 923 | 745 | PAPILA, HYGD, Drishti-GS, REFUGE validation |

68 PAPILA eyes labelled "suspect" are left out of the scores. The outlines for training the
segmentation networks come from G1020, ORIGA, REFUGE training and CRFO.

The diagnoses of G1020 are not used. In its training and validation images, even the
cup-to-disc ratio drawn by its own graders does not separate glaucoma from healthy eyes
(AUC 0.52, against 0.82 in ORIGA and 0.93 in REFUGE training). The model's score on the
G1020 test images is still listed in the results, on its own row.

## Results

See [RESULTS.md](RESULTS.md).

## Known limits

- At the fixed threshold it finds 70% to 84% of glaucoma in the held-out collections, below the 90% it was set for. Set the threshold on local patients before relying on it.
- Combining three readings has no proven benefit at new hospitals. A network trained on the optic nerve alone does as well there (average AUC 0.911 against 0.905, within the margin of error), though worse on the internal test.
- "Glaucoma" is defined differently by each dataset, from a full clinical examination to a reading of the photograph alone.
- Age, sex, ethnicity and disease stage are missing from most sources, so fairness across groups has not been measured.
- Every external set was collected for research, with more glaucoma than a screening camp would see.
- REFUGE validation contains new patients and a new camera, but the training data includes other patients from the same challenge. It is the least independent of the four.
- Highly myopic or tilted discs, and discs with other diseases, are under-represented.
