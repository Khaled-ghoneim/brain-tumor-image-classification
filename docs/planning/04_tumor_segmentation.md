# Stage 4: Tumor segmentation

**Status:** FLAIR-only pretrained inference path integrated; local data compatibility and quantitative validation remain unconfirmed

## What segmentation needs

True segmentation predicts pixel/voxel masks aligned with an image. The current `Healthy`/`Tumor` folder labels are image-level labels and cannot train a segmentation model. The project uses an externally pretrained model for a restricted FLAIR mode. Grad-CAM was removed; it was an explanation heatmap, not a segmentation method or a substitute for a predicted mask.

## Selected first checkpoint

Pretrained segmentation weights use external training data. This is a separate, explicit exception to the from-scratch plan for project-trained classifiers. Record source, version, license, input requirements, and validation limits.

[kiselyovd/brain-mri-segmentation](https://huggingface.co/kiselyovd/brain-mri-segmentation) is integrated as the first experimental checkpoint: SegFormer for one FLAIR MRI slice, with a binary tumor mask. Its model card reports Dice 0.655 and IoU 0.662 on a patient-held-out TCGA LGG test split, and lists an MIT license. It expects RGB FLAIR input through its Transformers processor. These are model-card results, not results on this project. The app pins revision `24899eb` and asks the user to confirm FLAIR, but cannot recognize the sequence itself. The local collection contains mixed MRI JPGs without sequence metadata, so compatibility for those files is unconfirmed.

### MRI: 3D alternative

[MONAI `brats_mri_segmentation`](https://project-monai.github.io/model-zoo.html) is a documented bundle for BraTS-style 3D MRI. It expects four co-registered channels (T1, T1c, T2, FLAIR) and outputs tumor-core, whole-tumor, and enhancing-tumor masks. It cannot directly consume one JPG slice or a single MRI sequence. Review the bundle's included license before redistribution.

### CT candidate not suitable for tumor segmentation

[BLAST-CT](https://github.com/biomedia-mira/blast-ct) provides downloadable/pre-fetchable weights and 3D NIfTI inference for traumatic brain injury. Its labels are intraparenchymal hemorrhage, extra-axial hemorrhage, perilesional edema, and intraventricular hemorrhage. These are not brain tumor labels, so do not use it to claim or display tumor segmentation.

## Decision and remaining selection gate

Use an externally pretrained, modality-specific segmentation model rather than training one from scratch at this stage. The FLAIR slice model is selected for an experimental, FLAIR-confirmed mode only; it is not established as compatible with the mixed local MRI JPGs. No reviewed model fits the current 2D CT JPGs for tumor segmentation. Do not use the FLAIR model on CT or unknown-sequence MRI. A published score does not establish performance on this project's images.

## Required gate before wider use or performance claims

- Keep the selected model/checkpoint revision pinned and retain its source URL, weight license, code license, and redistribution terms with the model metadata.
- Confirm which project inputs match the model (modality, MRI sequence, 2D/3D format, orientation, intensity normalization, and channel handling). The current image folders do not establish these properties.
- Define a privacy-safe qualification set and obtain reference masks if available. If no masks can be obtained, label any visual review as qualitative only and do not report local Dice/IoU or claim local validation.
- If reference masks are available, evaluate patient-level Dice/IoU, document empty-mask handling, and inspect false-positive/false-negative cases. Current records lack reliable patient IDs, so patient-independent evaluation is not currently possible.
- Preserve original geometry and alignment through preprocessing and prediction. Do not offer physical tumor size from the resulting mask until spacing and 3D geometry are available.
- Record checkpoint, preprocessing, limitations, and evaluation in MLflow without logging scans or identifying information. Keep download/storage outside Git unless redistribution is explicitly permitted.
- Show only a predicted mask from the segmenter, with an experimental/unvalidated notice. Grad-CAM has been removed from the interface and inference code.

Keep the current mode restricted to user-confirmed FLAIR inputs and preserve its experimental notice. Do not claim local performance or expand to CT/unknown-sequence MRI until the compatibility, license, and validation limits are resolved. Do not train a local segmenter from image-level folder labels.
