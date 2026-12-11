# Tumor segmentation inference

`flair.py` wraps the externally pretrained `kiselyovd/brain-mri-segmentation`
SegFormer checkpoint. The first segmentation request downloads the pinned
Hugging Face revision into the normal local model cache; uploaded scans are
processed locally and are not sent to Hugging Face.

The checkpoint accepts one RGB FLAIR MRI slice and returns a binary tumor mask.
It does not support CT or unknown MRI sequences. The app asks the user to confirm
FLAIR, but this is a user assertion, not automatic sequence recognition.

The model card reports Dice 0.655 and IoU 0.662 on its own TCGA LGG patient-held-
out split. These metrics do not describe this project's data. Local reference
masks and patient identifiers are not available, so the app output is an
experimental, unvalidated preview, not a measured segmentation result. It cannot
be used to estimate physical tumor size.
