# Model code layout

Implemented code is organized by responsibility. Some folders below are
reserved for later work; their README files describe intended contents and do
not imply that those features are implemented.

```text
modeling/
├── architectures/    implemented model definitions
├── training/         implemented training helpers
├── detection/        optional YOLO detection wrapper
├── preprocessing/    planned model-specific transforms
├── pipelines/        planned composition of model stages
├── evaluation/       planned shared metrics and reports
├── explainability/   no explanation method used by the app
└── segmentation/     pretrained FLAIR slice inference wrapper
```

Training entry points remain in `src/` so commands such as
`python -m src.two_stage_mri` stay stable. The application has no Grad-CAM path;
the legacy classification models remain available without attention overlays.
