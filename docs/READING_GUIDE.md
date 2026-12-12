# Project reading guide

This guide follows one scan through the project: where its label comes from, how it becomes a model input, how a model is trained and recorded, how selected checkpoints are loaded, and how the web page displays the result. Start with the [README](../README.md) for installation and copyable commands.

## Project at a glance

```text
Dataset/ folders and filenames
             │
             ▼
src/data.py ──discover labels, transform images, split data
             │
             ├── src/train.py ── train one config ──► MLflow run + checkpoint
             │                            ▲
             │                  src/experiments/tune.py
             │
             └── src/experiments/promote.py ──► models/<task>/model.pth
                                                    │
browser upload ──► app.py ──► src/pipeline.py ──────┘
                                      │
                                      ▼
                         modality → tumor → optional subtype
```

The four tasks are trained independently. They do not share learned weights. The pipeline combines them at inference time by passing the same image through the appropriate model stages.

## 1. Configuration and task names — `src/config.py`

`config.py` is the shared source for paths, labels, and device choice:

- `PROJECT_ROOT` is the repository directory. Dataset, model, upload, and MLflow paths are built relative to it.
- `DATA_DIR` points to `Dataset/`; `MODEL_DIR` to `models/`; `UPLOAD_DIR` to `static/uploads/`.
- `TRACKING_URI` points MLflow at the local SQLite file `mlflow.db`.
- `IMAGE_SIZE` is 128. Every image is converted to grayscale and resized to 128 × 128 pixels.
- `TASKS` defines each task's class names and their numeric order. For example, `modality` class 0 is CT and class 1 is MRI. The tumor tasks use Healthy=0 and Tumor=1. MRI subtype class order is glioma, meningioma, pituitary.
- `BRAINSCAN_DEVICE` accepts `auto`, `cpu`, or `cuda`. In `auto`, the process chooses CUDA when PyTorch reports it available, else CPU. Explicit `cuda` fails at startup if PyTorch cannot access a GPU.

The task name is passed from the CLI to the loader and trainer, stored in MLflow and the checkpoint, and used to choose a model path during prediction.

## 2. Dataset folders become labels — `src/data.py`

The dataset files are not packaged with the source repository. `discover_samples(task)` reads the expected folders and returns pairs shaped like `(image_path, integer_label)`.

| Task | Where images come from | How the class is assigned |
| --- | --- | --- |
| `modality` | The CT and MRI top-level folders | CT folder → CT; MRI folder → MRI |
| `ct_tumor` | CT `Healthy/` and `Tumor/` | Folder name |
| `mri_tumor` | MRI `Healthy/` and `Tumor/` | Folder name |
| `mri_subtype` | MRI `Tumor/` only | Filename begins with `glioma`, `meningioma`, or `pituitary` |

Only files ending in PNG, JPG/JPEG, BMP, TIF, or TIFF are included. At least five images per class are required before splitting. The subtype rule is a filename convention, not an annotation review. See [dataset source notes](data_sources.md) for collection attribution and outstanding provenance questions.

### Image transform

`ScanDataset` opens an image with Pillow, converts it to grayscale, resizes to 128 × 128, and converts pixels to a PyTorch tensor. A batch has the shape `(batch, 1, 128, 128)`. Both model architectures expect that single grayscale channel.

### Data partitions

`_split_indices()` creates repeatable train, validation, and test partitions using `StratifiedGroupKFold`. It first selects one of five folds as the test partition (about 20%). It then selects one fold from the remaining data for validation (about 16% of the remaining data). The rough proportions are therefore 64% train, 16% validation, and 20% test; stratification and group constraints can change exact counts.

Each file is hashed with SHA-256, and files with identical bytes are assigned to the same group so exact copies cannot land on both sides of a split. This does not find re-encoded copies, different slices from one scan, or images from the same person. Patient-independent evaluation needs patient or study identifiers, which the local dataset currently lacks.

`make_loaders()` returns train, validation, and test data loaders plus the ordered class names. The current trainer uses the train and validation loaders; it intentionally does not inspect the test loader during tuning. A final test evaluation workflow has not been implemented yet.

## 3. Model choices — `src/model.py`

`build_model(name, number_of_classes, dropout)` creates one of two models:

- **SmallCNN**: three convolution blocks with 16, 32, and 64 channels, ReLU activations, max pooling in the first two blocks, and adaptive average pooling. A dropout layer and linear layer map the features to class logits.
- **ResNet18**: torchvision's ResNet18 initialized without pretrained weights. The first convolution is changed for one grayscale channel and the final linear layer is changed to output the task's number of classes, with dropout before it.

Both models return raw logits, one value per class. Training passes those logits to cross-entropy loss. Inference applies softmax to convert them into scores that sum to one; the score is uncalibrated and must not be interpreted as medical certainty.

## 4. One model fit — `src/train.py`

`train_one()` is the shared training operation used by both the one-run CLI and the tuner:

1. Set the Python, NumPy, and PyTorch seeds.
2. Load this task's fixed data split.
3. Build the requested model and optimizer, and move the model and batches to the configured device.
4. For each epoch, train on the training partition with cross-entropy loss.
5. After each epoch, calculate validation accuracy and macro-F1.
6. Log the run settings, per-epoch loss and validation metrics, final model checkpoint, and validation metrics JSON to MLflow.

The optimizer choices are Adam, AdamW, and SGD. Training parameters are set by CLI flags. The validation metrics JSON contains accuracy, macro-F1, class names, and class support (the number of validation examples per class).

**Macro-F1** calculates an F1 score for each class and averages them equally. It can make poor performance on a smaller class more visible than overall accuracy. Use it to compare runs for the same task and data split; it does not replace an independent test evaluation.

Example single run:

```bash
python -m src.train --task mri_subtype --model resnet18 --optimizer adamw --learning-rate 0.001 --batch-size 32 --epochs 10 --dropout 0.2
```

### What MLflow contains

Each task name is an MLflow experiment. Each training configuration creates one run under that experiment. Parameters include task, architecture, optimizer, learning rate, batch size, epochs, dropout, image size, seed, and device. Metrics `train_loss`, `val_accuracy`, and `val_macro_f1` are logged after each epoch. Artifacts include:

- `checkpoint/model.pth`: task name, model name, ordered class names, dropout, and model weights.
- `metrics/validation.json`: final validation accuracy, macro-F1, class names, and support.

MLflow stores experiment metadata and artifacts locally using the SQLite tracking URI and local artifact storage. Keep `mlflow.db` and its MLflow artifact directory together when archiving experiments; the promoted `.pth` files alone do not contain the full trial history.

## 5. Hyperparameter search — `src/experiments/tune.py`

The tuner forms the Cartesian product of:

| Setting | Values |
| --- | --- |
| Architecture | `small_cnn`, `resnet18` |
| Optimizer | `adam`, `adamw`, `sgd` |
| Learning rate | `0.001`, `0.0001` |
| Batch size | `32`, `64` |
| Dropout | `0.2`, `0.4` |

That is 48 configurations for one task. The tuner shuffles each architecture's choices with the requested seed and alternates architectures as it selects configurations. `--max-runs` caps the number of full training jobs; the default is 8. With a small cap, the choices do not necessarily cover all optimizer and hyperparameter values. The same selected list can be reproduced with the same seed and code.

Example:

```bash
python -m src.experiments.tune --task mri_tumor --max-runs 12 --epochs 10 --seed 42
```

Run one tuner command per task. Use MLflow to compare runs inside that task's experiment. Do not compare raw scores between different tasks as if they measured the same problem.

## 6. Select and promote a checkpoint — `src/experiments/promote.py`

Choose a run based on validation metrics and its recorded parameters. Promotion downloads the run's checkpoint, checks that the checkpoint task matches the requested task, and copies it to:

```text
models/<task>/model.pth
```

For example:

```bash
python -m src.experiments.promote --task mri_tumor --run-id YOUR_RUN_ID
```

Promotion only changes which checkpoint the app loads; it does not delete the MLflow run. The app needs all four promoted paths. Model files are generated artifacts and are not source code.

## 7. The cascade — `src/pipeline.py`

`predict_pipeline(image)` applies the same image transform as training and makes predictions in this order:

1. Load the `modality` checkpoint and predict CT or MRI.
2. If CT, load `ct_tumor`; if MRI, load `mri_tumor`. Predict Healthy or Tumor.
3. If the modality is MRI **and** the MRI tumor model says Tumor, load `mri_subtype` and predict one of the three filename-derived subtype labels.

The result is a dictionary containing `modality`, `tumor`, and `tumor_task`, with `subtype` added only when that branch ran. Each prediction has a `label` and `score`. The `@lru_cache` on `_load_stage()` keeps loaded models in memory after the first request. A missing checkpoint raises a clear missing-model error for the page.

Because later stages depend on earlier predictions, an incorrect modality result selects the wrong detector, and a false Healthy result skips subtype classification. The four individual validation scores do not measure this combined cascade's end-to-end behavior. A held-out cascade evaluation is a needed next step.

## 8. Web interface — `app.py`, `templates/`, and `static/`

- `app.py` defines the Flask route. It accepts one image upload, limits uploads to 12 MB, checks the filename extension, saves the file under a random UUID name, opens it with Pillow, calls `predict_pipeline()`, and passes results or an error to the template. The development server uses `PORT` if provided, otherwise port 5000.
- `templates/layout.html` holds the shared document shell, font links, stylesheet link, and JavaScript link.
- `templates/predict.html` renders the NeuroScan upload form, pipeline explanation, upload preview, stage results, and research-only notice.
- `static/style.css` contains the responsive layout, colors, typography, and component styles.
- `static/app.js` handles drag and drop, local preview, removing a selected file, and the submit/loading state. It does not run inference; inference is done by the Flask process.
- `static/uploads/` contains the actual uploaded images and previews. The app does not automatically remove them.

The app is a local learning interface, not a production service. It binds to all interfaces by default and has no authentication or upload cleanup. Avoid using real patient data or making the server publicly accessible.

## 9. Useful files and generated outputs

| Path | Purpose |
| --- | --- |
| `README.md` | Setup and common commands |
| `docs/READING_GUIDE.md` | This walkthrough |
| `docs/PROJECT_PLAN.md` | Current implementation and next work |
| `docs/EXPERIMENT_LOG.md` | Selected exploratory MLflow runs |
| `docs/data_sources.md` | Dataset attribution and provenance gaps |
| `Dataset/` | Local source images; not committed to Git |
| `mlflow.db` and MLflow artifacts | Runs, metrics, parameters, checkpoints |
| `models/` | Promoted checkpoints the web app loads |
| `static/uploads/` | Locally saved uploaded images |

## 10. Limits and next evaluation work

- Verify each folder label and subtype filename against source annotations.
- Record dataset revision, licensing, patient IDs, and source lineage.
- Use patient/study-level grouping when IDs become available. Exact file hashes are only a narrow duplicate check.
- Train longer and run broader comparisons on GPU where available, recording the device in MLflow.
- Add final held-out evaluation for every task and for the complete cascade. Do not select models using the test partition.
- Check class-specific results and failure cases, not only one aggregate number.
- Keep any conclusions within an educational/research setting; this code does not establish clinical validity.
