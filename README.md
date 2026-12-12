# Brain Scan Classification

A small, readable machine learning project for classifying brain scan images. It has a staged prediction pipeline, repeatable training commands, MLflow experiment tracking, and a Flask web interface.

> **Research and learning only.** This project is not a medical device and must not be used to diagnose, screen, or make care decisions. It classifies whole images; it does not find, outline, or segment a tumor.

## What the project does

The pipeline makes one decision at a time. Each arrow is a separately trained classifier:

```text
                         ┌─ CT scan  → CT: Healthy or Tumor
uploaded scan → CT or MRI┤
                         └─ MRI scan → MRI: Healthy or Tumor
                                           └─ if Tumor → Glioma, Meningioma, or Pituitary
```

The modality model decides which tumor detector to run. The subtype model runs only for an MRI that the MRI detector classifies as `Tumor`. The result page shows the stages reached, the predicted class, and that class's softmax score. A softmax score is not a calibrated probability or a measure of clinical certainty.

## Start here

### 1. Prepare Python and PyTorch

Use Python 3.10 or newer. Create and activate a virtual environment if you want an isolated installation. Install `torch` and `torchvision` using the instructions for your operating system and hardware, then install the remaining project packages:

```bash
python -m pip install -r requirements.txt
```

PyTorch and torchvision are intentionally not pinned in `requirements.txt`: their correct build depends on your Python version and whether you use CPU or CUDA. A CUDA-capable computer also needs a compatible NVIDIA driver and a PyTorch build with CUDA support.

### 2. Put the dataset in place

The code expects this folder layout. Image files can be nested below these folders; PNG, JPG/JPEG, BMP, and TIFF are supported.

```text
Dataset/
├── Brain Tumor CT scan Images/
│   ├── Healthy/
│   └── Tumor/
└── Brain Tumor MRI images/
    ├── Healthy/
    └── Tumor/
```

For the MRI subtype task, the MRI `Tumor/` files must start with `glioma`, `meningioma`, or `pituitary` (case-insensitive), such as `glioma_001.jpg`. The current code derives these labels from the filename prefix. Check [the dataset source notes](docs/data_sources.md) before treating these as verified annotations. The dataset is not included in Git.

### 3. Train or use the selected checkpoints

Training and MLflow trials save to the project folder. The web app expects one selected checkpoint for each of the four tasks under `models/`:

```text
models/
├── modality/model.pth
├── ct_tumor/model.pth
├── mri_tumor/model.pth
└── mri_subtype/model.pth
```

Train and select a run for each task using the commands below. If those checkpoint files already exist, go to **Run the web app**.

## Train one model

Each training command fits one model configuration. Run it for each pipeline task:

```bash
python -m src.train --task modality --model resnet18 --optimizer adamw --learning-rate 0.001 --batch-size 32 --epochs 10
python -m src.train --task ct_tumor
python -m src.train --task mri_tumor
python -m src.train --task mri_subtype
```

Available tasks are `modality`, `ct_tumor`, `mri_tumor`, and `mri_subtype`. The single-run defaults are SmallCNN, Adam, learning rate `0.001`, batch size `32`, 10 epochs, and dropout `0.2`. Override them with `--model`, `--optimizer`, `--learning-rate`, `--batch-size`, `--epochs`, and `--dropout`. Supported model names are `small_cnn` and `resnet18`; optimizers are `adam`, `adamw`, and `sgd`.

## Compare configurations with MLflow

The tuner samples from a grid of 48 configurations per task: two model families, three optimizers, two learning rates, two batch sizes, and two dropout values. `--max-runs` limits compute. With at least two runs it alternates model families, but a short sweep is not guaranteed to cover every optimizer or hyperparameter value.

```bash
python -m src.experiments.tune --task modality --max-runs 12 --epochs 10
python -m src.experiments.tune --task ct_tumor --max-runs 12 --epochs 10
python -m src.experiments.tune --task mri_tumor --max-runs 12 --epochs 10
python -m src.experiments.tune --task mri_subtype --max-runs 12 --epochs 10
```

Runs are stored in the local `mlflow.db` database, grouped into one experiment per task. To browse them, start MLflow in a second terminal:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://localhost:5000> for the MLflow interface (use a different port if that port is busy). Compare runs **within the same task**, primarily by validation macro-F1. The run records its settings, device, per-epoch training loss and validation metrics, a checkpoint, and a validation metrics JSON file.

### Use the GPU

Device selection is controlled by `BRAINSCAN_DEVICE`:

```bash
# Automatically use CUDA when this PyTorch process can see it; otherwise use CPU.
python -m src.experiments.tune --task modality --max-runs 12 --epochs 10

# Require CUDA; exit with an error if CUDA is unavailable.
BRAINSCAN_DEVICE=cuda python -m src.experiments.tune --task modality --max-runs 12 --epochs 10

# Explicitly use CPU.
BRAINSCAN_DEVICE=cpu python -m src.train --task modality
```

The setting applies when the Python process starts. Use the same setting when launching the app if you want inference on the GPU. A successful CUDA run records `device=cuda` in its MLflow parameters.

### Promote selected runs

Copy one chosen run's checkpoint into the stable path used by the app. Replace each example ID with the MLflow run ID you selected for that task:

```bash
python -m src.experiments.promote --task modality --run-id YOUR_MODALITY_RUN_ID
python -m src.experiments.promote --task ct_tumor --run-id YOUR_CT_RUN_ID
python -m src.experiments.promote --task mri_tumor --run-id YOUR_MRI_TUMOR_RUN_ID
python -m src.experiments.promote --task mri_subtype --run-id YOUR_SUBTYPE_RUN_ID
```

Promotion checks that the run belongs to the requested task. It replaces that task's `models/<task>/model.pth`; MLflow keeps the original trial and its artifacts. The existing selection and its validation scores are recorded in [the experiment log](docs/EXPERIMENT_LOG.md).

## Run the web app

```bash
python app.py
```

Open <http://localhost:5000>. If the port is occupied, choose another one:

```bash
PORT=5001 python app.py
```

The page accepts PNG, JPG/JPEG, BMP, and TIFF uploads up to 12 MB. It previews the image, runs the pipeline, and shows the result of each stage. Uploaded files and their displayed previews are saved in `static/uploads/`; remove them manually when they are no longer needed. The server binds to `0.0.0.0` for local development. Do not expose it to a public network with real patient data.

## How the code is organized

```text
app.py                      Flask upload route and result page
src/
  config.py                 project paths, task labels, image size, device
  data.py                   label discovery, image transforms, data splits
  model.py                  SmallCNN and ResNet18 architectures
  train.py                  one training run and MLflow logging
  pipeline.py               staged inference using promoted checkpoints
  experiments/
    tune.py                 bounded hyperparameter search
    promote.py              copy a selected run to models/
templates/                  HTML page templates
static/                     CSS, browser JavaScript, and uploaded images
docs/
  READING_GUIDE.md          detailed walkthrough of the source and workflow
  PROJECT_PLAN.md           current state and remaining project work
  EXPERIMENT_LOG.md         tracked example runs and current selections
  data_sources.md           dataset attribution and provenance gaps
```

For the code walkthrough and details of the data split, experiment flow, and stage outputs, read [the project reading guide](docs/READING_GUIDE.md). See [the project plan](docs/PROJECT_PLAN.md) for work still needed.

## Important limitations

- The labels come from the current folder structure and MRI filename prefixes. Their medical correctness has not been independently checked.
- The split keeps exact byte-identical images together, but there are no patient or study IDs to prevent related images appearing in different splits.
- Training and hyperparameter selection use validation data. A held-out test partition is created, but the project does not yet report final per-task or end-to-end pipeline test results.
- Current runs are exploratory and have short training schedules. Validation scores are not evidence of generalization or clinical performance.
- The system classifies the image as a whole and does not detect tumor location, size, boundaries, or segmentation masks.
- This is an educational research project, not a clinical tool.
