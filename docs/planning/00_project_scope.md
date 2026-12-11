# Stage 0: Project scope

**Status:** planning

## Medical AI context

There is no single agreed count of “brain problems.” Classifications cover different scopes, and many neurological conditions affect both the central and peripheral nervous systems. WHO describes broad groups including epilepsy and headache disorders; neurodegenerative, cerebrovascular, infectious/neuroimmune, neuromuscular, neurodevelopmental, traumatic, and nervous-system cancer conditions. These are categories, not a count of every diagnosis. [WHO: scope of neurological disorders](https://apps.who.int/gb/ebwha/pdf_files/WHA75-REC1/A75_REC1_Interactive_en.pdf#page=153)

This project narrows the field to **brain tumor imaging** because the local collection is arranged as CT and MRI scans with `Healthy` and `Tumor` folders. MRI filenames under `Tumor` also appear to encode glioma, meningioma, and pituitary labels, alongside generic `tumor` filenames; see the data audit. Brain tumors include primary and metastatic tumors and many histologic types. NCI lists categories such as astrocytic/glial, meningeal, ependymal, embryonal, germ-cell, and pineal tumors. Filename labels are candidate dataset categories, not a substitute for verified histology or molecular diagnosis. [NCI: adult CNS tumor overview](https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq) · [NCI: rare brain and spine tumor types](https://www.cancer.gov/rare-brain-spine-tumor/tumors)

## Purpose and limits

The goal is a research and education demo that makes a staged image-analysis pipeline understandable. It is not a medical device and must not be used for diagnosis, triage, treatment decisions, or reassurance. It cannot replace radiology interpretation, pathology, or clinical context.

## Planned pipeline

1. Validate the input image and determine whether it matches supported inputs.
2. Recognize CT vs MRI.
3. Predict the dataset-defined `Healthy` or `Tumor` label with a modality-specific model.
4. Evaluate a compatible externally pretrained tumor-segmentation model as a separate research demo. Use locally trained segmentation only if suitable masks later become available.
5. Estimate area/volume only from a validated mask and physical image geometry.
6. Consider subtype classification only if reliable subtype labels are available.

Each stage has a separate plan and completion gate in this folder. A model score or rejection must never be presented as proof that a tumor is or is not present.

## Current product decisions

- Prefer an already-trained external segmentation model, subject to a compatibility, license, and local-validation gate. A FLAIR-only model is integrated for an experimental preview; it is not validated on the local collection.
- Grad-CAM has been removed from the app and is not part of the target pipeline.
- Keep segmentation research-only. A public benchmark does not establish performance on this collection.
