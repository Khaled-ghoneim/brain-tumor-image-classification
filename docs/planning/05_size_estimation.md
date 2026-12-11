# Stage 5: Size estimation

**Status:** deferred until valid segmentation and image geometry are available

## Task

Estimate tumor area or volume from a validated segmentation mask. This is measurement from a mask, not a separate image classifier.

## Requirements

- A tumor mask validated against reference annotations.
- Pixel spacing for 2D area in physical units.
- Voxel spacing and a complete 3D scan/series for volume.
- Consistent image orientation and geometry preserved from input through prediction.
- A documented method for multiple disconnected regions and empty masks.

The current JPG folders do not document reliable physical spacing or 3D series membership. A pretrained segmenter's mask does not supply that missing geometry. Pixel counts alone are not physical tumor size. Do not display mm² or volume from resized JPGs.

## Gate

Proceed only after geometry and mask alignment are verified end to end, then compare measurements against reference annotations on held-out cases.
