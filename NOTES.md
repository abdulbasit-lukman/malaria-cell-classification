# Design notes

## The one-sentence version
I trained a lightweight image classifier to tell parasitized from uninfected
red blood cells, and — the important part — I evaluated it on patients the
model had never seen, because that is the only honest estimate of how it
would do on a new patient.

## Why patient-level splitting matters (the core idea)
Each patient contributes many cells (median ~33 parasitized cells per infected
patient, up to 633). Cells from the same patient share the slide, staining,
microscope settings and the patient's own blood characteristics. If you split
randomly by cell, near-duplicates of test cells sit in the training set, and
the model partly memorises patients/slides instead of learning what a parasite
looks like. Accuracy looks great and means little. Splitting by patient ID
(parsed from the filenames) guarantees zero overlap: every test cell comes
from a person absent from training. The README reports both numbers so the
size of the leakage effect is visible, not hidden.

## Why MobileNetV2 + logistic regression
- MobileNetV2 is a small convolutional network (~3.5M parameters) designed
  for phones. A malaria tool that needs a server GPU is useless in a rural
  clinic; one that could run on a phone attached to a microscope is not.
- It was pretrained on ImageNet (1.2M everyday photos). Transfer learning:
  early layers already detect edges/textures, so with ~19k training cells we
  only train a simple logistic-regression head on its 1280 pooled features.
  Less overfitting, minutes of training on CPU, and the head is interpretable
  as a linear score.
- Design trade-off: freezing the backbone may leave some accuracy on
  the table versus full fine-tuning. That is future work; the frozen version
  is the honest lightweight baseline.

## Why these metrics
- Sensitivity (recall) = fraction of parasitized cells caught. Missing
  malaria is the dangerous error, so sensitivity matters most clinically.
- Specificity = fraction of uninfected cells correctly cleared; low
  specificity means false alarms and wasted confirmatory tests.
- ROC-AUC summarises ranking quality across all thresholds; the confusion
  matrix shows the actual error counts at the 0.5 threshold.
- Cell-level metrics are NOT patient diagnosis. A real system aggregates
  many cells per patient and reports parasitaemia; 50% parasitized cells in
  this dataset is artificial balance, nothing like real blood.

## Grad-CAM — what it does and does not prove
Grad-CAM highlights image regions that most increased the parasitized score.
If highlights sit on the dark chromatin dot / parasite body inside the cell,
that is reassuring. If they sit on cell edges or background stain, the model
may be using shortcuts. It is a sanity check for a parasitologist to review,
not proof the model "understands" malaria — saliency maps can look plausible
even for wrong reasons, which is why the figure includes mistakes (false
negative / false positive), not only successes.

## Limitations to state before anyone asks
1. Single site (Chittagong, Bangladesh), one staining/microscope pipeline.
   Performance on Nigerian slides or phone-through-microscope images is
   unproven — local validation is the key next step.
2. *P. falciparum* only, no species or life-stage distinction.
3. Artificially balanced classes; real parasitaemia is far lower, so
   precision in the field would differ.
4. Dataset licence is not stated by NLM (see README) — confirm before
   journal submission; raw images are not redistributed here.
5. This is decision support research, not a diagnostic device. No clinical
   claim is made.

## Likely questions and short answers
- "Why is your accuracy lower than papers reporting 98%?" — Because those
  usually split by cell, leaking patients across splits. My random-split
  comparison reproduces that inflated number; the patient-split number is
  the one that estimates performance on new patients.
- "Could you fine-tune for higher accuracy?" — Probably, and it is listed
  as future work. The frozen-backbone model is the deployable-size baseline.
- "What would make this publishable?" — Patient-split rigour + lightweight
  on-device reporting + Grad-CAM reviewed by a parasitologist + ideally a
  small local validation set. A plain accuracy claim would not be.
