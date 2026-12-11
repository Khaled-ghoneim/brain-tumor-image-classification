# Exploratory CT/MRI baseline results

**Run date:** 2026-12-11
**Status:** completed; research/education only

Separate compact CNN baselines were trained from random initialization using
the local image collection. Checkpoints were selected by validation loss; the
held-out partitions below were evaluated once after selection. The partitions
group exact-content SHA-256 duplicates, but patient and per-file source IDs are
unavailable. These are exploratory image-level metrics, not patient- or
source-independent estimates and not clinical performance.

Dataset terms and upstream licenses also remain unresolved. Do not redistribute
the checkpoints or use these results to make clinical claims. Near-duplicate
images and source-specific shortcuts have not been assessed.

## Held-out metrics

| Modality | Test images | Accuracy | Tumor sensitivity | Healthy specificity | Macro precision | Macro F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CT | 923 | 0.9404 | 0.9325 | 0.9493 | 0.9399 | 0.9403 | 0.9828 |
| MRI | 988 | 0.9494 | 0.9574 | 0.9350 | 0.9440 | 0.9451 | 0.9788 |

Confusion matrices use rows as actual labels and columns as predicted labels,
ordered `Healthy`, `Tumor`:

- CT: `[[412, 22], [33, 456]]`
- MRI: `[[331, 23], [27, 607]]`

## Split and reproducibility record

| Modality | Train | Validation | Test | Best epoch |
| --- | ---: | ---: | ---: | ---: |
| CT | 2,956 | 739 | 923 | 10 |
| MRI | 3,208 | 804 | 988 | 8 |

- Split: deterministic two-stage `StratifiedGroupKFold`, grouped by exact
  content hash; approximate 64/16/20 proportions.
- Seed: `42`.
- Input processing: grayscale, histogram equalization, resize to 128 × 128.
- Dataset manifest SHA-256:
  `5735e1c88b3a8f225d5bb9f7c66eb7f4b09ae19d028d02dff9dba8994ec4e802`
- Training code fingerprint SHA-256:
  `47bcdd663bb36ea2f246870aac6c6e6ec7e11edcc2a47512b15f3e3d707274da`
- Git revision: unavailable because the repository has no commits yet.
- MLflow experiment: `brain-tumor-modality-baselines`.
- CT run ID: `efaa171d218548b3adc7f00634e9fab1`.
- MRI run ID: `30e7cf2e93064948b5fdecb23499bb11`.

Local reports, split manifests, metadata, and model checkpoints are under
`src/models/baselines/` and are ignored by Git. Tracking data is in the ignored
`mlflow.db` and `mlruns/`. The run did not log images or patient identifiers.

## Interpretation and next gate

The metrics show that this implementation can train and separately evaluate CT
and MRI image-level classifiers on the current folder labels. They do not
establish generalization to new patients, sources, acquisition protocols, or
clinical populations. The high scores should be reviewed for source and
near-duplicate shortcuts before choosing a model.

Do not connect these artifacts to the Flask interface yet. First resolve dataset
terms and provenance as far as possible, review false predictions and potential
near-duplicates, and decide whether the image-level result is sufficient for
another explicitly exploratory project milestone. Patient/source-grouped
evaluation remains the preferred gate if privacy-safe grouping data can be
recovered.
