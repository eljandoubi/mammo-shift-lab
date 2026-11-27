# mammo-shift-lab

How much of a frozen encoder's malignant-versus-benign signal on mammograms survives a change of collection?

A linear probe is trained on one public collection (CBIS-DDSM) and tested on another (CMMD), then the other way round. Each result is set against a probe trained and tested inside the same collection. Two label-free fixes are tried (standardising each collection on its own, and CORAL), and every claim is checked against controls.

Everything runs on public data and public checkpoints. Nothing here is a clinical claim: the unit is a whole breast image, the labels come from the collections' own tables, and neither encoder was built for mammography.

## Questions, written before the evaluation was run

- H1, transfer gap. A probe tested on the other collection scores lower than one tested on its own collection. For an encoder and a direction it is supported if the 95% interval of the AUC difference (same collection minus other collection, raw features) lies above 0.03, refuted if it lies below 0.03, and inconclusive otherwise.
- H2, the collection is easy to read out. A linear probe tells CBIS-DDSM images from CMMD images with an AUC above 0.95 for both encoders. Refuted if either is below 0.90.
- H3, label-free alignment helps. Standardising each collection with its own statistics, or CORAL, raises the AUC on the other collection. Supported for an encoder, a direction and a method if the 95% interval of the difference (aligned minus raw) lies above 0.
- Control. With the patient labels shuffled, the within-collection AUC stays within 0.5 plus or minus 0.05. If it does not, the pipeline leaks and no number below can be trusted.

There are 2 encoders and 2 directions (4 cells for H1) and 2 alignment methods (8 cells for H3). No multiplicity correction is applied: read the intervals, not the verdicts.

This section was committed (ce74fe9) before the evaluation ran on the stored features. After that commit three things were added: a leak check (the same-collection protocol with folds that split patients), a table that applies the rules above mechanically, and the rule for duplicate images described under Data. No threshold changed. The duplicate rule first merged labels across patients too. One CMMD image turned out to be affected after the first full run, so the rule now applies only to copies from the same patient; no estimate or interval bound moved by more than 0.003. A run of the evaluation on the first 839 and the first 1,680 images checked that the code runs; its numbers were not read.

<!-- reading:start -->
## What the numbers say

With frozen features, a probe loses 0.05 to 0.17 AUC on the other collection, neither label-free fix brings it back, and the signal is weak to begin with.

- Inside one collection the AUC is only 0.63 to 0.71 (DINOv2: 0.708 on CBIS-DDSM and 0.683 on CMMD; BiomedCLIP: 0.664 and 0.626). A probe on a whole-image embedding is no lesion detector, and what it picks up can be density, view or scanner.
- H1 is supported in three of four cells. Tested on the other collection, the DINOv2 probe loses 0.080 [0.057, 0.104] AUC when trained on CMMD and 0.049 [0.024, 0.076] when trained on CBIS-DDSM; the BiomedCLIP probe loses 0.170 [0.136, 0.201] and 0.079 [0.039, 0.119]. The DINOv2 cell trained on CBIS-DDSM is inconclusive under the rule fixed in advance, because its lower bound is below 0.03. All four intervals stay above 0.
- DINOv2 keeps an AUC of 0.63 on the other collection in both directions. The BiomedCLIP probe trained on CMMD scores 0.494 [0.472, 0.517] on CBIS-DDSM, which is chance. For both encoders the loss is larger in the direction trained on CMMD; the two training sets differ in size (1,889 and 3,032 images), so the study cannot separate direction from size.
- H2 is supported: a linear probe tells the two collections apart with an AUC of 1.000 for both encoders. The features carry the collection; the study did not test whether the cross-collection probe relies on it.
- H3 is supported in none of the 8 cells. Standardising each collection on its own changes nothing in 3 cells and lowers the AUC in 1 (BiomedCLIP on CMMD, -0.040 [-0.064, -0.016]). CORAL changes nothing in 2 cells and lowers the AUC in 2 (DINOv2 on CBIS-DDSM, -0.022 [-0.036, -0.007]; BiomedCLIP on CMMD, -0.027 [-0.044, -0.011]). Matching means, variances and covariances is not enough here, and the study does not say what would be.
- The shuffled-label control passes: the AUC is 0.477 to 0.512, inside the band fixed in advance. Folds that split patients raise the AUC by 0.016 [0.006, 0.027] for DINOv2 on CBIS-DDSM and by less than 0.01 in the other three cells (those intervals include 0): the leak is real in one cell and small. Zero-shot BiomedCLIP with two prompts is at chance (0.507 and 0.515).
- Training on both collections changes nothing: the pooled probe is within 0.012 of the same-collection probe in every cell, and every interval includes 0.
- Scores follow the prevalence of the training collection. With DINOv2 trained on the other collection, the mean predicted probability is 0.59 on CBIS-DDSM (base rate 0.44) and 0.44 on CMMD (base rate 0.57), and the ECE rises from 0.040 and 0.030 to 0.150 and 0.182. Where the ranking carries over, the scores still need recalibrating on the target collection.
<!-- reading:end -->

## Data

| | CBIS-DDSM | CMMD |
|---|---|---|
| Source | TCIA, curated subset of the Digital Database for Screening Mammography | TCIA, Chinese Mammography Database |
| Images | film mammograms, digitised, 16 bit | digital mammograms from a GE Senographe DS (TCIA page), 8 bit (2 images are 16 bit), for presentation |
| Licence | CC BY 3.0 | CC BY 4.0 |
| Unit used here | one full mammogram per series, 3,103 series (3,032 images once copies are dropped) | all views of the side with the finding, cohort D1 (1,889 images) |
| Label | malignant if any finding on the image is malignant; benign and benign without callback are benign | biopsy-confirmed malignant or benign |

CMMD cohort D2 holds malignant cases only and is left out. Patients of cohort D1 with findings that disagree (two sides, or two labels) or without a downloadable series are dropped, so that every kept patient has one side, one label and one finding type. The numbers actually used are in the table of the results section: 3,032 CBIS-DDSM images of 1,566 patients and 1,889 CMMD images of 945 patients.

Copies. 72 images were dropped because their canvas was identical to an earlier one. In 71 cases (CBIS-DDSM) the same mammogram is listed under a mass finding and under a calcification finding of one patient. In 16 of them the two labels differ, and the kept image is labelled malignant when its copy was (8 images). The 72nd is a CMMD image that appears under two patients with different labels. It is kept once with its own label.

Mask check. The breast region fills a median of 43% (CBIS-DDSM) and 36% (CMMD) of its bounding box. In 2 CBIS-DDSM images it fills more than 80% of it (one fills all of it). They were kept. No image is under 8%.

## Method

### Images

Each DICOM becomes one 8-bit canvas of 672 by 448 pixels:

1. Reduce the image to a long side of 1,024 pixels and set the window from its 1st and 99.5th percentiles.
2. Zero the bright constant film borders.
3. Take the largest bright region as the breast. This also removes film markers and burned-in text that sit apart from it.
4. Mirror the image so that the chest wall is on the left.
5. Crop to the breast with a 2% margin and rescale to fit the portrait canvas. Pixels outside the breast are zero.

### Encoders

Frozen and not fine-tuned. DINOv2 base reads the canvas at its own size and gives the CLS token and the mean of the patch tokens (1,536 numbers). BiomedCLIP reads the canvas padded to a square and resized to 224 pixels (512 numbers). On a GPU both run in half precision, and the features are stored as float16.

### Probe

L2 logistic regression on standardised features. The regularisation strength is chosen among four values by patient-grouped 3-fold cross-validation inside the training rows only.

### Protocols

- Same collection: patient-grouped 5-fold cross-validation inside one collection. The official CBIS-DDSM train and test split is not used, and mass and calcification cases are pooled.
- Other collection, raw: train on every image of one collection, test on every image of the other, features standardised with the training collection's statistics.
- Other collection, each collection standardised on its own: both collections standardised with their own means and variances. No labels of the test collection are used.
- Other collection, CORAL: as above, then both sides projected on the top 128 principal directions of the pooled features and the training side recoloured to the covariance of the test side. No labels of the test collection are used.
- Pooled: patient-grouped 5-fold cross-validation over both collections together.
- Controls: the patient labels of one collection shuffled, then the same-collection protocol; a linear probe that tells the two collections apart; zero-shot BiomedCLIP with two fixed prompts.

### Statistics

AUC is computed per image. Every interval is a 95% percentile interval over 1,000 bootstrap resamples that draw whole patients. Differences between two protocols use the same resamples. Folds never split a patient, except in the leak control. Seed 0 everywhere.

## Results

<!-- results:start -->

### Verdicts against the thresholds fixed in advance

| Encoder | Trained on, tested on | H1 gap (raw) | H3 standardised | H3 CORAL | Shuffled control | Collection probe (H2) |
|---|---|---|---|---|---|---|
| DINOv2 base | CMMD to CBIS-DDSM | supported (0.080 [0.057, 0.104]) | not shown (-0.001 [-0.004, 0.002]) | worse than raw (-0.022 [-0.036, -0.007]) | ok (0.477 [0.456, 0.499]) | supported (1.000 [1.000, 1.000]) |
| DINOv2 base | CBIS-DDSM to CMMD | inconclusive (0.049 [0.024, 0.076]) | not shown (-0.004 [-0.013, 0.004]) | not shown (-0.023 [-0.047, 0.003]) | ok (0.512 [0.486, 0.538]) | supported (1.000 [1.000, 1.000]) |
| BiomedCLIP | CMMD to CBIS-DDSM | supported (0.170 [0.136, 0.201]) | not shown (-0.001 [-0.002, 0.001]) | not shown (0.007 [-0.001, 0.014]) | ok (0.480 [0.456, 0.502]) | supported (1.000 [1.000, 1.000]) |
| BiomedCLIP | CBIS-DDSM to CMMD | supported (0.079 [0.039, 0.119]) | worse than raw (-0.040 [-0.064, -0.016]) | worse than raw (-0.027 [-0.044, -0.011]) | ok (0.491 [0.463, 0.519]) | supported (1.000 [1.000, 1.000]) |

### Data used

| Collection | Images | Patients | Malignant images |
|---|---|---|---|
| CBIS-DDSM | 3032 | 1566 | 1347 (44%) |
| CMMD | 1889 | 945 | 1081 (57%) |

### DINOv2 base: AUC with 95% patient-bootstrap intervals

| Training and test | Test on CBIS-DDSM | Test on CMMD |
|---|---|---|
| Same collection, patient-grouped 5-fold | 0.708 [0.688, 0.730] | 0.683 [0.654, 0.712] |
| Control: same collection, folds that split patients (a leak) | 0.725 [0.705, 0.746] | 0.690 [0.663, 0.719] |
| Other collection, raw features | 0.628 [0.604, 0.654] | 0.634 [0.607, 0.660] |
| Other collection, each collection standardised on its own | 0.628 [0.603, 0.654] | 0.630 [0.603, 0.656] |
| Other collection, standardised + CORAL | 0.607 [0.583, 0.631] | 0.612 [0.585, 0.637] |
| Both collections pooled, patient-grouped 5-fold | 0.704 [0.683, 0.727] | 0.695 [0.668, 0.722] |
| Control: patient labels shuffled, same collection | 0.477 [0.456, 0.499] | 0.512 [0.486, 0.538] |

Paired differences (DINOv2 base):

| AUC difference | Test on CBIS-DDSM | Test on CMMD |
|---|---|---|
| Same collection minus other collection (raw) | 0.080 [0.057, 0.104] | 0.049 [0.024, 0.076] |
| Same collection minus other collection (standardised) | 0.081 [0.058, 0.105] | 0.053 [0.024, 0.080] |
| Same collection minus other collection (CORAL) | 0.101 [0.077, 0.125] | 0.072 [0.040, 0.101] |
| Standardised minus raw, other collection | -0.001 [-0.004, 0.002] | -0.004 [-0.013, 0.004] |
| CORAL minus raw, other collection | -0.022 [-0.036, -0.007] | -0.023 [-0.047, 0.003] |
| Pooled minus same collection | -0.004 [-0.017, 0.008] | 0.012 [-0.004, 0.027] |
| Image folds minus patient folds (size of the leak) | 0.016 [0.006, 0.027] | 0.006 [-0.008, 0.021] |

Calibration (DINOv2 base):

| Test collection | Training | Brier | ECE | Mean predicted | Base rate |
|---|---|---|---|---|---|
| CBIS-DDSM | same collection | 0.216 | 0.040 | 0.45 | 0.44 |
| CBIS-DDSM | other collection, raw | 0.257 | 0.150 | 0.59 | 0.44 |
| CMMD | same collection | 0.220 | 0.030 | 0.57 | 0.57 |
| CMMD | other collection, raw | 0.279 | 0.182 | 0.44 | 0.57 |

### BiomedCLIP: AUC with 95% patient-bootstrap intervals

| Training and test | Test on CBIS-DDSM | Test on CMMD |
|---|---|---|
| Same collection, patient-grouped 5-fold | 0.664 [0.643, 0.684] | 0.626 [0.596, 0.656] |
| Control: same collection, folds that split patients (a leak) | 0.671 [0.650, 0.692] | 0.635 [0.606, 0.664] |
| Other collection, raw features | 0.494 [0.472, 0.517] | 0.547 [0.519, 0.575] |
| Other collection, each collection standardised on its own | 0.493 [0.471, 0.517] | 0.507 [0.480, 0.535] |
| Other collection, standardised + CORAL | 0.500 [0.478, 0.523] | 0.520 [0.491, 0.548] |
| Both collections pooled, patient-grouped 5-fold | 0.669 [0.649, 0.691] | 0.625 [0.598, 0.652] |
| Control: patient labels shuffled, same collection | 0.480 [0.456, 0.502] | 0.491 [0.463, 0.519] |
| Zero-shot prompts (BiomedCLIP only) | 0.507 [0.486, 0.530] | 0.515 [0.488, 0.542] |

Paired differences (BiomedCLIP):

| AUC difference | Test on CBIS-DDSM | Test on CMMD |
|---|---|---|
| Same collection minus other collection (raw) | 0.170 [0.136, 0.201] | 0.079 [0.039, 0.119] |
| Same collection minus other collection (standardised) | 0.171 [0.137, 0.202] | 0.119 [0.077, 0.164] |
| Same collection minus other collection (CORAL) | 0.163 [0.131, 0.195] | 0.106 [0.063, 0.147] |
| Standardised minus raw, other collection | -0.001 [-0.002, 0.001] | -0.040 [-0.064, -0.016] |
| CORAL minus raw, other collection | 0.007 [-0.001, 0.014] | -0.027 [-0.044, -0.011] |
| Pooled minus same collection | 0.005 [-0.008, 0.019] | -0.001 [-0.023, 0.020] |
| Image folds minus patient folds (size of the leak) | 0.008 [-0.003, 0.017] | 0.009 [-0.001, 0.018] |

Calibration (BiomedCLIP):

| Test collection | Training | Brier | ECE | Mean predicted | Base rate |
|---|---|---|---|---|---|
| CBIS-DDSM | same collection | 0.227 | 0.028 | 0.44 | 0.44 |
| CBIS-DDSM | other collection, raw | 0.256 | 0.079 | 0.49 | 0.44 |
| CMMD | same collection | 0.233 | 0.028 | 0.57 | 0.57 |
| CMMD | other collection, raw | 0.281 | 0.161 | 0.56 | 0.57 |

### Can the encoder tell the collections apart?

| Encoder | Linear probe AUC |
|---|---|
| DINOv2 base | 1.000 [1.000, 1.000] |
| BiomedCLIP | 1.000 [1.000, 1.000] |

<!-- results:end -->

## Limits

- The unit is a whole breast image. Labels belong to a finding, not to the image as a whole, and the findings are small. A probe on global features can pick up density, view or scanner instead of the lesion.
- The two collections differ in scanner, bit depth, population, years and how the labels were made. "Collection" here is a bundle of differences. The study cannot say which of them matters.
- Both encoders were trained on other images (natural pictures for DINOv2, figures of papers for BiomedCLIP). A model trained on mammograms may behave differently.
- Both collections give about two images per patient: CMMD 944 patients with two images and one with one (the two views of the side with the finding, as far as the files tell, since the view tag is empty), CBIS-DDSM 3,032 images of 1,566 patients, one to four each. The bootstrap resamples patients, but the probe still sees correlated images.
- The training sets differ in size. A probe trained on all of CBIS-DDSM (3,032 images) sees twice as many images as one trained on four fifths of CMMD (about 1,510), and a probe trained on all of CMMD (1,889) sees fewer than one trained on four fifths of CBIS-DDSM (about 2,430). Size can shrink a gap in one direction and widen it in the other.
- The edge trimming handles one border after the other (top, bottom, left, right), so a bright film strip on two borders can survive on the second.
- No multiplicity correction, one seed for the folds, one split of the data.
- No claim about radiologists, screening or a product.

## Reproduce

```
uv sync --extra embed
uv run mammoshift manifest --work work
uv run mammoshift fetch --work work --workers 16
uv run mammoshift consolidate --work work
uv run mammoshift embed --work work
uv run mammoshift evaluate --work work --out results
uv run mammoshift report --results results/results.json --readme README.md
```

`fetch` is resumable and takes `--minutes` as a time budget. `embed` is the only step that needs a GPU. The two encoder classes are not covered by the test suite (they were run on a real GPU); the helpers around them are tested.

Run record. Fetching, preprocessing and embedding ran on one free Colab T4 in 6 chunks (about 44 minutes). The versions are in `results/embed_meta.json` (Python 3.13.16, torch 2.14.1, transformers 5.22.1). The evaluation ran on a laptop CPU in about 2.5 minutes. `features_*.npz` hold 4,948 rows; the 27 that `consolidate` dropped as copies afterwards are not read by the evaluation.

`results/` holds the inputs of the last step (`index.csv`, the features of every image in `features_*.npz`, the prompt features, the manifest), so the evaluation and the tables can be redone without a GPU and without downloading the images:

```
uv run mammoshift evaluate --work results --out results
uv run mammoshift report --results results/results.json --readme README.md
```

CI runs `ruff format --check`, `ruff check` and the tests with a coverage gate of 85%:

```
uv sync --group dev
uv run pytest --cov
```

`scripts/mutants.py` applies each of its hand-made faults to the source one at a time and lists those the tests miss. It is not part of CI. Its last run caught 50 of 50 (`results/mutants.txt`):

```
uv run python scripts/mutants.py
```

## Data citations

- Cui, Y., Li, Y., Xing, D., Bai, T., Dong, J., Zhu, J. The Chinese Mammography Database (CMMD): an online mammography database with biopsy confirmed types for machine diagnosis of breast. The Cancer Imaging Archive (2021). doi:10.7937/tcia.eqde-4b16
- Sawyer-Lee, R., Gimenez, F., Hoogi, A., Rubin, D. Curated Breast Imaging Subset of Digital Database for Screening Mammography (CBIS-DDSM). The Cancer Imaging Archive (2016). doi:10.7937/K9/TCIA.2016.7O02S9CY
- Lee, R.S., Gimenez, F., Hoogi, A., Miyake, K.K., Gorovoy, M., Rubin, D.L. A curated mammography data set for use in computer-aided detection and diagnosis research. Scientific Data 4, 170177 (2017).
- Clark, K. et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. Journal of Digital Imaging 26(6), 1045-1057 (2013).

Models and method: Oquab et al., DINOv2 (arXiv:2304.07193); Zhang et al., BiomedCLIP (arXiv:2303.00915); Sun, Feng and Saenko, Return of Frustratingly Easy Domain Adaptation, AAAI 2016 (CORAL).

Code: MIT licence.
