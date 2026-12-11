# Project planning

This folder describes the planned rebuild of the brain imaging AI demo. It is planning documentation, not a description of implemented features.

## Documents by stage

| Stage | Document | Purpose |
| --- | --- | --- |
| 0 | [Project scope](00_project_scope.md) | Medical AI context, tumor focus, intended use, and goals |
| 1 | [Data audit](01_data_audit.md) | Dataset contents, provenance, labels, and gaps to resolve |
| 2 | [Modality recognition](02_modality_recognition.md) | Identify CT vs MRI and handle uncertain inputs |
| 3 | [Tumor presence](03_tumor_presence.md) | Separate CT and MRI tumor/no-tumor classification |
| 4 | [Tumor segmentation](04_tumor_segmentation.md) | Compare downloadable models and requirements for masks |
| 5 | [Size estimation](05_size_estimation.md) | Convert validated masks to area or volume |
| 6 | [Tumor type](06_tumor_type.md) | Requirements for tumor subtype classification |
| Shared | [Evaluation and MLflow](07_evaluation_mlflow.md) | Reproducible experiment tracking and metrics |
| Shared | [Demo and deployment](08_demo_and_deployment.md) | Target repository layout and safe demo behavior |
| Roadmap | [Rebuild roadmap](09_rebuild_roadmap.md) | Sequence, dependencies, and completion gates |
| Kickoff | [Problem, strategy, and implementation review](10_problem_strategy_implementation.md) | Current-state summary and first proposed work slice |
| Results | [Exploratory CT/MRI baselines](11_baseline_results.md) | Held-out metrics, split details, and limitations |
| Decisions | [Current decisions and open gates](12_decisions_and_open_gates.md) | Pretrained segmentation decision, Grad-CAM retirement, and remaining choices |
| Results | [CT/MRI modality recognition](13_modality_results.md) | Held-out modality-model metrics and limitations |

## Current status

The project is in planning and data review. Exploratory classification baselines and a CT/MRI modality classifier have run. A pretrained FLAIR MRI segmentation path is integrated for experimental use; the model cannot verify sequence compatibility, and it has not been evaluated on local reference masks. Grad-CAM has been removed from the app. See [current decisions](12_decisions_and_open_gates.md).

## Shared constraints

- Research and education only; not for diagnosis, triage, treatment, or reassurance.
- Keep raw scans out of Git and do not log scans or patient-identifying information in MLflow.
- Do not reintroduce Grad-CAM into the demo.
- Do not describe image-level classifier labels or explanation heatmaps as segmentation.
- Treat outputs as unsupported/uncertain if the input does not match a model's modality and acquisition requirements.
- Verify data sources, licenses, and pretrained model licenses before redistribution.
