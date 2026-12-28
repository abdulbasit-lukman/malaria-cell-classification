# Malaria Parasite Detection from Red-Blood-Cell Images

**Question:** Can a lightweight, phone-sized image model distinguish
parasitized from uninfected red blood cells — and how well does it really do
on **patients it has never seen**?

Most published results on this dataset split images randomly, so cells from
the same patient/slide appear in both training and test sets (leakage). This
project's differentiator is methodological: **patient-level train/validation/
test splits with zero patient overlap**, a lightweight MobileNetV2 model
suitable for on-device use in low-resource clinics, Grad-CAM explainability
(including mistakes), and a same-protocol random-split comparison that
quantifies the leakage effect instead of hiding it.

## Headline results (held-out patients)

Test set: 3,580 cells from 30 patients never seen in training
(1,468 parasitized, 2,112 uninfected), threshold 0.5.

| Metric | Patient-level split (honest) | Random cell split (leaky, for comparison) |
|---|---|---|
| Accuracy | **0.926** | 0.938 |
| Precision | 0.905 | 0.947 |
| Sensitivity (recall) | **0.916** | 0.930 |
| Specificity | **0.933** | 0.946 |
| F1 | 0.911 | 0.938 |
| ROC-AUC | **0.976** | 0.979 |

Confusion matrix (patient-level test): TN 1,971 · FP 141 · FN 123 · TP 1,345.
Validation set (30 different patients, 4,322 cells): accuracy 0.896,
sensitivity 0.858, specificity 0.939, ROC-AUC 0.961. Full numbers in
[`results/metrics.json`](results/metrics.json).

**Reading the leakage comparison honestly:** with a frozen pretrained
backbone, the random split inflates accuracy by ~1.2 points and F1 by ~2.8
points (AUC by only 0.003). The two test sets also differ in class mix
(41% vs 50% parasitized), so this is an indicative, not perfectly controlled,
comparison. The patient-level numbers are the ones that estimate performance
on a new patient — and they are lower than the 95–98% headline accuracies
commonly reported on this dataset with cell-level splits and fine-tuned
networks. That gap is the point.

![Split comparison](figures/split_comparison.svg)
![Confusion matrix](figures/confusion_matrix.svg)
![ROC curve](figures/roc_curve.svg)

## Dataset

NIH/NLM Malaria Cell Images dataset (Lister Hill National Center for
Biomedical Communications): 27,558 segmented single-cell images from
Giemsa-stained thin blood smears — 13,779 parasitized, 13,779 uninfected —
from 200 patients at Chittagong Medical College Hospital, Bangladesh
(150 *P. falciparum*-infected patients contributing both parasitized and
uninfected cells; 50 healthy volunteers contributing uninfected cells only).
Expert-annotated; de-identified.

- Landing page: https://lhncbc.nlm.nih.gov/LHC-downloads/dataset.html
- Direct download used here: https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip
- Source paper: Rajaraman et al. 2018, *PeerJ* 6:e4568,
  https://doi.org/10.7717/peerj.4568
- **Licence: not stated by NLM (unverified).** Widely used in published
  research with citation, but terms should be confirmed with NLM before
  journal submission. Raw images are **not redistributed** in this repo
  (`data/` is gitignored); download them from the link above.

Patient IDs are encoded in filenames (e.g. `C100P61ThinF_IMG_..._cell_162.png`
= infected patient; `C12NThinF_...` = healthy volunteer) and parsed in
`src/data.py`. Verified on download: 27,558 PNGs, 200 unique patients,
150 contributing parasitized cells, 50 healthy-only.

## Method

1. **Patient-level split (seed 42), stratified by patient type**
   (infected vs healthy), 70/15/15:
   train 140 patients / 19,656 cells · validation 30 / 4,322 ·
   test 30 / 3,580. Zero patient overlap, asserted in code; patient lists
   are recorded in `results/metrics.json`.
2. **Model:** MobileNetV2 pretrained on ImageNet, backbone frozen,
   128×128 input, 1280-d pooled features → logistic-regression head
   (standardised features, C=1.0). MobileNetV2 (~3.5M parameters) is
   designed for on-device inference — relevant where a clinic may have a
   phone and a microscope but no server.
3. **Augmentation:** horizontal flips of training images only (via flipped
   feature extraction). No augmentation touches validation/test.
4. **Leakage comparison:** identical protocol retrained on a naive random
   cell-level 70/15/15 split, evaluated on its test set, clearly labelled.
5. **Explainability:** Grad-CAM on the final convolutional block against
   the exact evaluated classifier (scaler folded into the head weights),
   shown for a correct parasitized cell, a correct uninfected cell, a
   missed parasitized cell (false negative) and a false alarm.

![Grad-CAM examples](figures/gradcam_examples.svg)

Grad-CAM is a sanity check for expert review, not proof of understanding:
saliency can look plausible for wrong reasons, and the error examples above
are included deliberately. A parasitologist should judge whether highlights
fall on parasite structures (e.g. chromatin) or on stain/edge shortcuts.

## Limitations

- **Not a diagnostic device.** Cell-level classification on artificially
  balanced data (50% parasitized) is not patient diagnosis; real
  parasitaemia is far lower, so field precision would differ. A real system
  must aggregate cells per patient and be clinically validated.
- **Single site, single pipeline:** one hospital in Bangladesh, specific
  staining/microscopes. Performance on Nigerian slides or
  phone-through-microscope images is unproven — local validation is the
  key next step, ideally with expert slide-reading review.
- ***P. falciparum* only;** no species or life-stage distinction.
- **Frozen backbone:** full fine-tuning would likely raise accuracy; this is
  the lightweight, CPU-trainable baseline. Threshold is fixed at 0.5;
  clinical use would tune it for sensitivity and report calibration.
- **Licence unverified** (above); confirm with NLM before publication.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && cd data
curl -L -o cell_images.zip https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip
unzip cell_images.zip && cd ..
.venv/bin/python train.py --smoke   # tiny subset, verifies the pipeline
.venv/bin/python train.py           # full run; features cached in data/
```

Compute note: the full run here was CPU-only. Feature extraction for
27,558 images (plus flipped copies) dominated (~60 min wall-clock on a
shared 4-core VM; ~12 min for the flipped pass alone once uncontended).
With the cache present, retraining the head and regenerating all
figures/metrics takes a few minutes.

## Key takeaways

- Evaluation design can matter more than model choice: the same model
  scores differently depending on whether patients leak across splits,
  and reporting both numbers is more credible than reporting the bigger one.
- Transfer learning makes a medical-imaging baseline feasible on CPU with
  no GPU, at a deliberate accuracy trade-off versus fine-tuning.
- Sensitivity/specificity and error counts communicate clinical risk
  better than a single accuracy figure.
- Explainability figures must include failures, or they are marketing.

Design notes: [`NOTES.md`](NOTES.md).

## Possible paper angle

Patient-split benchmark + lightweight on-device model + Grad-CAM reviewed by
a parasitologist, ideally plus a small local (Nigerian) validation set.
A plain "CNN reaches ~97%" claim on this saturated dataset would not be
publishable on its own.
