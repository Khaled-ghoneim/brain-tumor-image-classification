# CT/MRI modality recognition results

**Run date:** 2026-12-11
**Model:** compact CNN trained from scratch
**Device:** CPU (`torch.cuda.is_available()` was false in the training environment)
**Best checkpoint:** epoch 10
**MLflow run:** `b175035837ea47188f9e038f3133d6e7`

## Held-out result

The test set contains 1,921 exact-content-grouped images. The model achieved:

- Accuracy: **99.38%**
- Balanced accuracy: **99.36%**
- Macro F1: **99.37%**

Confusion matrix (rows are actual, columns predicted; order `CT`, `MRI`):

| Actual \ Predicted | CT | MRI |
| --- | ---: | ---: |
| CT | 920 | 10 |
| MRI | 2 | 989 |

The app reports `Uncertain` when the top softmax score is below 0.70. This is an
engineering threshold, not calibrated confidence and not a guarantee of
out-of-distribution detection.

## Split and limitations

There are 6,155 training, 1,542 validation, and 1,921 test images. Splits group
identical SHA-256 content hashes. The local manifest attributes every image to
one collection-level Kaggle source and has no patient IDs. This evaluation does
not test generalization to an unseen source, scanner, patient population, or
near-duplicate images. The unusually high score may reflect acquisition or
collection-specific image style as well as modality. Do not treat it as clinical
performance.

The checkpoint and detailed report are saved locally under the Git-ignored
`src/models/modality/` directory and are not distributed while the training
data license is unresolved. Re-run with `python -m src.modality_train` after
obtaining the dataset.
