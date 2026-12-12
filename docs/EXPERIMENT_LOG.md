# Starter experiment log

These are exploratory runs from the local MLflow database (`mlflow.db`). Most ran for two epochs; the two rows marked CUDA ran for ten epochs. The values below are **validation macro-F1**, not held-out test results. Use the MLflow run IDs below to inspect the complete parameters, per-epoch metrics, and checkpoints.

| Task | Model and settings | Validation macro-F1 | MLflow run ID |
| --- | --- | ---: | --- |
| Modality | ResNet18, SGD, lr 0.001, batch 32, dropout 0.2 | 0.9851 | `1de8845c4ff64de28b23aa60e126ff5f` |
| Modality | SmallCNN, SGD, lr 0.0001, batch 32, dropout 0.2 — CUDA | 0.3452 | `bb442b0a8bc240c19cf5638c4318a4e6` |
| Modality | ResNet18, SGD, lr 0.001, batch 64, dropout 0.2 — CUDA | 0.9896 | `e19d45293b3a4695859327c3b0bb2867` |
| Modality | SmallCNN, Adam, lr 0.001, batch 64, dropout 0.2 | 0.9818 | `90f94a1a29e14374a71d1a2f9d659fc7` |
| Modality | SmallCNN, SGD, lr 0.001, batch 64, dropout 0.2 | 0.3452 | `43756e86f1d945b8b0b82775204b99ac` |
| Modality | ResNet18, SGD, lr 0.0001, batch 32, dropout 0.2 | 0.9539 | `7f6310026a7e4626880a20945fafc4fb` |
| CT tumor | SmallCNN, Adam, lr 0.001, batch 32, dropout 0.2 | 0.7787 | `31042cc4ee5945b7ba8d96be8b4179da` |
| CT tumor | SmallCNN, Adam, lr 0.001, batch 64, dropout 0.2 | 0.7886 | `8d00f78e47af417e901a77c0baa34923` |
| CT tumor | SmallCNN, SGD, lr 0.001, batch 64, dropout 0.2 | 0.3276 | `c025eb573eec4ed783060ae7fb3c2ed1` |
| CT tumor | SmallCNN, AdamW, lr 0.0001, batch 32, dropout 0.4 | 0.6920 | `7d9826a6b60f4db0909da46cefc6161a` |
| CT tumor | ResNet18, AdamW, lr 0.001, batch 64, dropout 0.4 | 0.9553 | `6df0c9b8e01a4836810105a0c84716a6` |
| MRI tumor | SmallCNN, Adam, lr 0.001, batch 32, dropout 0.2 | 0.6256 | `904a71b8fa6f4ac6ae981301ede6bdaf` |
| MRI tumor | SmallCNN, Adam, lr 0.001, batch 64, dropout 0.2 | 0.5636 | `b79ebde111c34f6ebac3ebd7e619e903` |
| MRI tumor | SmallCNN, SGD, lr 0.001, batch 64, dropout 0.2 | 0.3614 | `39efeaf54b6b49d39c5b0fdd1ae8b0aa` |
| MRI tumor | SmallCNN, AdamW, lr 0.0001, batch 32, dropout 0.4 | 0.3614 | `3887cbdd35ae471ca73fe7ee4d6fb8c0` |
| MRI tumor | ResNet18, AdamW, lr 0.001, batch 64, dropout 0.4 | 0.8340 | `c124f77e0427469a91a82fda3cefec3a` |
| MRI subtype | SmallCNN, Adam, lr 0.001, batch 32, dropout 0.2 | 0.3507 | `6759be1acfd34270ae8c2af88495dc38` |
| MRI subtype | SmallCNN, Adam, lr 0.001, batch 64, dropout 0.2 | 0.2264 | `f0c28c02879241f894b427aa0efd1cc4` |
| MRI subtype | SmallCNN, SGD, lr 0.001, batch 64, dropout 0.2 | 0.2264 | `5faffa6fea9d488986cb17195076fd38` |
| MRI subtype | SmallCNN, AdamW, lr 0.0001, batch 32, dropout 0.4 | 0.2264 | `8df34e24faaf4a3694a28fb71a1fec39` |
| MRI subtype | ResNet18, AdamW, lr 0.001, batch 64, dropout 0.4 | 0.7220 | `2647759c1b3e4072a5a10d49cdbb5ec0` |

## Currently promoted checkpoints

The app's `models/<task>/model.pth` files currently point to these best observed validation runs:

- `modality`: `e19d45293b3a4695859327c3b0bb2867` (CUDA run)
- `ct_tumor`: `6df0c9b8e01a4836810105a0c84716a6`
- `mri_tumor`: `c124f77e0427469a91a82fda3cefec3a`
- `mri_subtype`: `2647759c1b3e4072a5a10d49cdbb5ec0`

Most rows are two-epoch exploratory runs. The two entries marked CUDA ran for ten epochs; the remaining promoted checkpoints are CPU-trained. Increase training duration, expand the search, check label quality, and use a final held-out evaluation before interpreting or sharing model performance. Exact copies are grouped, but patient-level separation is unavailable.

One additional modality trial was interrupted when the first exploratory sweep was stopped; it is marked `KILLED` in MLflow and is not included in the comparison above.
