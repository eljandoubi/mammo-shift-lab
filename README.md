# mammo-shift-lab

How much of a frozen encoder's malignant-versus-benign signal on mammograms survives a change of dataset?

A linear probe is trained on one public collection (CBIS-DDSM) and tested on another (CMMD), then the other way round. Each result is set against a probe trained and tested inside the same collection. Two label-free fixes are tried (standardising each collection on its own, and CORAL), and every claim is checked against controls.

Everything runs on public data and public checkpoints. Nothing here is a clinical claim: the unit is a whole breast image, the labels come from the collections' own tables, and neither encoder was trained on mammography.

## Questions, written before any model was fitted

- H1, transfer gap. A probe tested on the other collection scores lower than one tested on its own collection. For an encoder and a direction it is supported if the 95% interval of the AUC difference (same collection minus other collection, raw features) lies above 0.03, refuted if it lies below 0.03, and inconclusive otherwise.
- H2, the collection is easy to read out. A linear probe tells CBIS-DDSM images from CMMD images with an AUC above 0.95 for both encoders. Refuted if either is below 0.90.
- H3, label-free alignment helps. Standardising each collection with its own statistics, or CORAL, raises the AUC on the other collection. Supported for an encoder, a direction and a method if the 95% interval of the difference (aligned minus raw) lies above 0.
- Control. With the patient labels shuffled, the within-collection AUC stays within 0.5 plus or minus 0.05. If it does not, the pipeline leaks and no number below can be trusted.

There are 2 encoders and 2 directions (4 cells for H1) and 2 alignment methods (8 cells for H3). No multiplicity correction is applied: read the intervals, not the verdicts.

<!-- reading:start -->
<!-- reading:end -->

## Data

| | CBIS-DDSM | CMMD |
|---|---|---|
| Source | TCIA, curated subset of the Digital Database for Screening Mammography | TCIA, Chinese Mammography Database |
| Images | film mammograms, digitised, 16 bit | digital mammograms from a GE Senographe DS (TCIA page), 8 bit, for presentation |
| Licence | CC BY 3.0 | CC BY 4.0 |
| Unit used here | one full mammogram per series, 3,103 series | all views of the side with the finding, cohort D1 |
| Label | malignant if any finding on the image is malignant; benign and benign without callback are benign | biopsy-confirmed malignant or benign |

CMMD cohort D2 holds malignant cases only and is left out. Patients of cohort D1 with findings that disagree (two sides, or two labels) or without a downloadable series are dropped, so that every kept patient has one side, one label and one finding type. The numbers actually used are in the table of the results section.

## Method

**Images.** Each DICOM becomes one 8-bit canvas of 672 by 448 pixels:

1. Reduce the image to a long side of 1,024 pixels and set the window from its 1st and 99.5th percentiles.
2. Zero the bright constant film borders.
3. Take the largest bright region as the breast. This also removes film markers and burned-in text that sit apart from it.
4. Mirror the image so that the chest wall is on the left.
5. Crop to the breast with a 2% margin and rescale to fit the portrait canvas. Pixels outside the breast are zero.

**Encoders.** Frozen and not fine-tuned. DINOv2 base reads the canvas at its own size and gives the CLS token and the mean of the patch tokens (1,536 numbers). BiomedCLIP reads the canvas padded to a square and resized to 224 pixels (512 numbers).

**Probe.** L2 logistic regression on standardised features. The regularisation strength is chosen among four values by patient-grouped 3-fold cross-validation inside the training rows only.

**Protocols.**
- *Same collection:* patient-grouped 5-fold cross-validation inside one collection.
- *Other collection, raw:* train on every image of one collection, test on every image of the other, features standardised with the training collection's statistics.
- *Other collection, each collection standardised on its own:* both collections standardised with their own means and variances. No labels of the test collection are used.
- *Other collection, CORAL:* as above, then both sides projected on the top 128 principal directions of the pooled features and the training side recoloured to the covariance of the test side. No labels of the test collection are used.
- *Pooled:* patient-grouped 5-fold cross-validation over both collections together.
- *Controls:* the patient labels of one collection shuffled, then the same-collection protocol; a linear probe that tells the two collections apart; zero-shot BiomedCLIP with two fixed prompts.

**Statistics.** AUC is computed per image. Every interval is a 95% percentile interval over 1,000 bootstrap resamples that draw whole patients. Differences between two protocols use the same resamples. Folds never split a patient. Seed 0 everywhere.

<!-- results:start -->
<!-- results:end -->

## Limits

- The unit is a whole breast image. Labels belong to a finding, not to the image as a whole, and the findings are small. A probe on global features can pick up density, view or scanner instead of the lesion.
- The two collections differ in scanner, bit depth, population, years and how the labels were made. "Collection" here is a bundle of differences. The study cannot say which of them matters.
- Both encoders were trained on other images (natural pictures for DINOv2, figures of papers for BiomedCLIP). A model trained on mammograms may behave differently.
- CMMD contributes two images per patient (usually the two views of the side with the finding); CBIS-DDSM one. The bootstrap resamples patients, but the probe still sees correlated images.
- Patients of CBIS-DDSM with several findings of different kinds are labelled by the worst one.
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

`fetch` is resumable and takes `--minutes` as a time budget. `embed` is the only step that needs a GPU, and the only one not covered by the test suite (the two encoder classes were run on a real GPU, the helpers around them are tested). The tests, `ruff` and the coverage gate run in CI:

```
uv sync --group dev
uv run pytest --cov
uv run python scripts/mutants.py
```

`scripts/mutants.py` applies each of its hand-made faults to the source one at a time and lists those the tests miss.

## Data citations

- Cui, Y., Li, Y., Xing, D., Bai, T., Dong, J., Zhu, J. The Chinese Mammography Database (CMMD): an online mammography database with biopsy confirmed types for machine diagnosis of breast. The Cancer Imaging Archive (2021). doi:10.7937/tcia.eqde-4b16
- Sawyer-Lee, R., Gimenez, F., Hoogi, A., Rubin, D. Curated Breast Imaging Subset of Digital Database for Screening Mammography (CBIS-DDSM). The Cancer Imaging Archive (2016). doi:10.7937/K9/TCIA.2016.7O02S9CY
- Lee, R.S., Gimenez, F., Hoogi, A., Miyake, K.K., Gorovoy, M., Rubin, D.L. A curated mammography data set for use in computer-aided detection and diagnosis research. Scientific Data 4, 170177 (2017).
- Clark, K. et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. Journal of Digital Imaging 26(6), 1045-1057 (2013).

Models and method: Oquab et al., DINOv2 (arXiv:2304.07193); Zhang et al., BiomedCLIP (arXiv:2303.00915); Sun, Feng and Saenko, Return of Frustratingly Easy Domain Adaptation, AAAI 2016 (CORAL).

Code: MIT licence.
