# Stage 6: Tumor type

**Status:** candidate MRI filename labels found; verification required

## Task

Predict a defined tumor subtype only if local data contains reliable subtype labels and a suitable reference standard. MRI tumor filenames currently suggest glioma, meningioma, and pituitary categories, plus generic/untyped `tumor` files. The directory loader currently groups all of them under the single `Tumor` folder. These filename-derived labels are promising candidates, but must be checked against source provenance and label definitions before training. Imaging predictions cannot replace histopathology or molecular testing.

## Requirements

- Verify filename-derived candidate classes (`glioma`, `meningioma`, `pituitary`) and keep generic `tumor` as untyped unless its subtype can be established.
- Explicit class definitions and label provenance.
- Sufficient cases per class and patient/source-grouped splits.
- A clear distinction between primary/metastatic tumors and histologic/molecular classes.
- Per-class metrics, uncertainty, and a held-out evaluation set.

## Gate

Proceed to an exploratory MRI subtype baseline only after verifying label provenance, class definitions, and patient/source splits. Keep generic tumor as an unknown/other class or exclude it by a documented rule; do not silently assign it to one of the named subtypes. Keep subtype predictions unavailable in the demo until held-out evaluation and limitations are documented.
