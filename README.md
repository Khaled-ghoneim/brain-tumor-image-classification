# Brain Tumor Image Classification Demo

> **Project status:** partial experimental implementation. Classifier baselines
> and a FLAIR-only segmentation path exist, but the planned multi-stage system,
> patient-level validation, and local segmentation evaluation are incomplete.
> See the staged plans in [docs/planning/](docs/planning/README.md).

A small Flask and PyTorch portfolio project for classifying brain CT/MRI images as **Healthy** or **Tumor**, with an experimental pretrained segmentation preview for confirmed FLAIR MRI slices.

> **Research and education only.** This software is not a medical device and must not be used to diagnose, triage, or make treatment decisions. The optional tumor mask uses an external FLAIR-only checkpoint, has not been validated on this project, and must not be treated as a diagnosis. Grad-CAM has been removed from the app.

## What it does

- Serves a Flask web interface with sign-up and login.
- Preprocesses an uploaded image as grayscale, histogram equalizes it, and resizes it to 128 × 128.
- Runs a CNN classifier, with optional CNN feature + KNN and CNN feature + K-Means pipelines.
- Displays a pretrained segmentation mask overlay when the user confirms the upload is one FLAIR MRI slice. The model cannot verify this sequence.
- Grad-CAM was removed; classifier predictions no longer show an attention heatmap.
- Stores user credentials as password hashes and gives each uploaded image a generated filename.

The current labels are image-level classes: `Healthy` and `Tumor`. The UI calls the classifier confidence a score; it is not calibrated probability and should not be interpreted as clinical certainty.

## Repository layout

```text
app.py                    Flask application
src/config.py             Paths and training settings
src/dataset.py            Dataset loading and preprocessing
src/train.py              Model training entry point
src/modeling/architectures/  CNN architecture definitions
src/modeling/training/      Legacy CNN and classical model training helpers
src/modeling/inference.py   Legacy classifier model loading and predictions
src/modeling/detection/     Optional YOLO tumor detector
src/modeling/pipelines/     Planned multi-model inference flows
src/modeling/preprocessing/ Planned model-specific transforms
src/modeling/evaluation/    Planned shared evaluation tools
src/modeling/explainability/ No explanation method used by the app
src/modeling/segmentation/  External FLAIR MRI segmentation inference wrapper
src/model_code/             Compatibility imports for older code
src/model_loader.py         Compatibility imports for older code
src/models/               Saved model artifacts and class metadata
templates/                Flask pages
static/                   CSS and upload storage
Dataset/                  Local training data (not included in Docker image)
```

## Run locally

Use the existing `ai` Conda environment when it already has PyTorch installed.
The requirements file installs the web and image packages without replacing
your PyTorch build:

```bash
conda activate ai
python -m pip install --no-cache-dir -r requirements.txt
python app.py
```

The local app uses the PyTorch and torchvision versions already installed in
that environment, including CUDA support when available. In a new environment,
install a matching PyTorch/torchvision build for your hardware first using the
[official PyTorch selector](https://pytorch.org/get-started/locally/), then
install `requirements.txt`.

Open <http://localhost:5000>, create an account, then upload a CT or MRI image for classification. Segmentation is limited to a known FLAIR MRI slice. Set a private session key before running beyond a local demo:

```bash
export FLASK_SECRET_KEY="replace-with-a-long-random-secret"
python app.py
```

Train the CT-versus-MRI modality recognizer before starting the app if its
checkpoint is missing:

```bash
python -m src.modality_train
```

This trains a small CNN from the local CT and MRI folders, selects weights on a
validation split, and reports the held-out test metrics in the terminal and
MLflow. It groups exact duplicate files, but patient and source IDs are unknown,
so it is exploratory image-level performance. Outputs are stored under the
Git-ignored `src/models/modality/` directory; train locally before using the
modality gate if the checkpoint is missing. The app shows the predicted
modality before the selected classifier. Its score is not calibrated and does
not guarantee out-of-distribution detection.

The application initializes `database.db` on startup. Existing plaintext passwords from the original version are upgraded to password hashes after a successful login.

The first segmentation request downloads the pinned model revision from Hugging Face into the local model cache. Install the requirements first; the model runs locally after download. The app does not send uploaded scans to Hugging Face.

### MLflow tracing

The Flask app sends classifier and segmentation inference traces to the existing MLflow tracking
server at `http://127.0.0.1:5001`, experiment ID `1`. Start that server before
starting the app. Traces include the selected pipeline or segmentation model ID,
input dimensions, and completion status; scan pixels, masks, filenames, account
IDs, predicted labels, and confidence values are excluded. No tracking
credentials are stored in the repository.

## Dataset layout and training

Place image folders in this layout; folder names become class labels:

```text
Dataset/
├── Brain Tumor CT scan Images/
│   ├── Healthy/
│   └── Tumor/
└── Brain Tumor MRI images/
    ├── Healthy/
    └── Tumor/
```

Train from the project root:

```bash
python -m src.train
```

Training writes the CNN, KNN, and K-Means artifacts plus the class metadata under `src/models/`. The legacy training loader combines CT and MRI images and makes a deterministic five-fold stratified split grouped by exact file content, so byte-identical copies stay together. Patient and source IDs are unavailable, so this does not prevent related images from the same patient or source collection crossing partitions. Treat any resulting score as exploratory image-level performance, not patient-independent or clinical performance.

### Separate CT/MRI baselines

The rebuild baseline path trains separate CNNs for CT and MRI, with fixed
train/validation/test partitions grouped by exact file SHA-256. It verifies the
manifest against the current files before training, selects a checkpoint using
validation loss, and reports held-out confusion matrices, tumor sensitivity,
healthy specificity, macro precision/F1, and ROC-AUC when defined. Runs and
metadata are recorded in a local SQLite-backed MLflow store; generated checkpoints
and tracking data are ignored by Git.

After installing `requirements.txt` and a matching PyTorch build, run:

```bash
python -m src.baseline_train
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The data does not provide patient or per-file source IDs, and its license and
upstream terms remain unresolved. This path can only produce exploratory
image-level results; exact-content grouping does not prevent patient, source, or
near-duplicate leakage. Do not treat these results as patient-independent or
clinical performance, and do not connect these artifacts to the web app until
their evaluation and input limits have been reviewed. The original
`python -m src.train` command remains the legacy pooled CNN/KNN/K-Means workflow.

### Two-stage MRI classification

Run `python -m src.two_stage_mri` to train an MRI tumor-presence classifier,
then an MRI tumor-subtype classifier. The second model uses only the
filename-derived `glioma`, `meningioma`, and `pituitary` candidate labels;
the 587 generic `tumor` filenames are excluded because they do not specify a
subtype. These candidate labels are not medically verified. Both stages use
the deterministic exact-content grouped train/validation/test policy and log
to the existing local MLflow SQLite store at experiment ID 1, which is also
used by the MLflow UI. Checkpoints,
reports, and split manifests are written under the ignored
`src/models/two_stage_mri/` directory. Results remain exploratory and
image-level, not patient-independent or clinical performance.

The dataset source notes are in `Dataset/Brain Tumor CT scan Images/CT image source.txt` and `Dataset/Brain Tumor MRI images/MRI image source.txt`. Check the licenses and terms for each upstream dataset before redistributing images or model weights.

## Docker

Build and start the web app:

```bash
export FLASK_SECRET_KEY="replace-with-a-long-random-secret"
docker compose up --build
```

Open <http://localhost:5000>. Docker persists uploads and the SQLite database in separate named volumes. The image excludes `Dataset/` so a multi-gigabyte dataset is not copied into the build. To train in a one-off container, mount the local dataset:

```bash
docker compose run --rm \
  -v "$PWD/Dataset:/app/Dataset" \
  brain-tumor-app python -m src.train
```

The training artifacts are written to the container filesystem; copy them out or mount `src/models/` if you need to retain newly trained models. This Docker setup installs CPU-only PyTorch, so it does not download CUDA libraries. The local Conda instructions above keep the PyTorch build already installed on your machine.

## Known issues and next steps

See [ISSUES.md](ISSUES.md) and [the current planning decisions](docs/planning/12_decisions_and_open_gates.md). The app now has an experimental MRI FLAIR segmentation path using a pinned external checkpoint. It is not locally validated; compatibility depends on the user correctly identifying FLAIR. CT segmentation, reference masks, and patient-level local evaluation remain open. The project cannot train segmentation from its current image-level labels.

## Portfolio tips

1. **Make the evaluation reproducible.** Add patient-level train/validation/test splits, fixed seeds, a saved experiment configuration, and a script that reports sensitivity, specificity, precision, recall, F1, ROC-AUC, and a confusion matrix with confidence intervals.
2. **Separate modalities.** Report CT and MRI results independently or train and evaluate separate models. A pooled score can hide modality-specific failures.
3. **Show baselines and ablations.** Compare against a simple baseline and explain why CNN, KNN, or clustering is appropriate. K-Means is unsupervised and should not be presented as a validated diagnostic classifier.
4. **Validate the pretrained segmentation path.** Obtain compatible reference masks and patient identifiers; evaluate Dice/IoU on held-out patients. Until then, retain its experimental/unvalidated label. Find a CT tumor-specific checkpoint only if CT segmentation is needed.
5. **Improve the demo story.** Add a sample image, model card, data/license citations, limitations, screenshots, and a short demo video. Avoid patient data in screenshots and never claim clinical readiness.
6. **Keep operations secure.** Use a strong secret, HTTPS, upload retention/deletion controls, rate limiting, and a production WSGI server before deploying publicly.

## License

No project license is currently specified. Add one that matches your intended use and the licenses of the datasets and dependencies before publishing or redistributing the repository.
