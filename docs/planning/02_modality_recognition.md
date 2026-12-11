# Stage 2: Modality recognition

**Status:** CNN training and app inference path implemented; held-out run and source-independent validation pending

## Task

Classify a supported 2D scan image as CT or MRI, then detect uncertain or out-of-scope inputs. The modality folders provide provisional labels, but their mixed upstream sources may create shortcuts: a classifier could distinguish collection-specific image style rather than modality itself.

## First model

`python -m src.modality_train` trains the existing compact 2D CNN from random initialization to distinguish `CT` from `MRI`. It uses the local folders, existing preprocessing, validation-loss checkpoint selection, and a final held-out report. Exact-content duplicates are grouped; patient and file-source identifiers remain unavailable. Model outputs are saved under the ignored `src/models/modality/` path and loaded by the web app. The checkpoint is not distributed while the training-data licensing terms remain unresolved.

## Validation requirements

- Split by source/patient group if possible, not by random image alone.
- Test whether performance holds across the different source collections. Current source metadata attributes the entire collection to one Kaggle package, so this cannot yet be checked.
- Inspect false predictions and confidence behavior.
- Evaluate uncertain/OOD behavior separately; ordinary softmax confidence is not a reliable OOD guarantee.
- When confidence is below 0.70, report `Uncertain`; do not use this threshold as a clinical or OOD guarantee.

## Gate

The app displays the modality prediction for every upload. The FLAIR segmenter is blocked unless the modality model predicts MRI above the experimental 0.70 threshold and the user confirms the MRI sequence is FLAIR. This is a cautious demo gate, not proof of modality or sequence. Source/patient-grouped evaluation remains required before stronger claims.
