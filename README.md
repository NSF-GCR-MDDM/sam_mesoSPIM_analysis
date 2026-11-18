# mesoSPIM Analysis

Analysis tools for identifying and reconstructing fluorescence tracks in mesoSPIM image stacks. The pipeline is primarily designed for color-center imaging in LiF, but the image-processing tools are generally applicable to fluorescence image stacks.

Analysis-specific settings are stored in config files.

The general analysis approach is:

## Calculate metadata

1. Estimate image backgrounds and noise levels to identify good frames and fiducial regions for analysis, using `estimate_metadata.py` (median and MAD of each downsampled frame) or `2d_analysis.py --METADATA_ONLY` (full background estimate, no clustering).
2. Plot baseline and noise vs. frame number with `plot_metadata.py`.

## 2D cluster finding

1. (Optional) Dark-frame subtraction.
2. Identify and remove hot pixels.
3. Estimate and subtract image backgrounds (median filter or CMA).
4. Normalize by a local noise estimate, apply a Gaussian blur, and identify candidate clusters using hysteresis thresholding.
5. Reject clusters occurring in only a single z slice.
6. (Optional) Bridge clusters within `bridge_max_distance_px` in the same and neighboring z slices into a single convex hull.
7. Mask surviving clusters, interpolate the local background beneath them, and store the background-subtracted intensity of each cluster pixel.

### Command-line arguments

- `--darkFile`
- `--startFrame`
- `--endFrame`
- `--config`
- `--PLOT_CLUSTERS`
- `--PLOT_INTEGRALS`
- `--METADATA_ONLY`
- `--STACK_FRAMES`
- `--DISABLE_NEIGHBOR_FILTERING`

## 3D clustering

1. Associate overlapping 2D clusters in neighboring z slices to form 3D clusters.
2. Merge connected clusters when multiple 2D clusters join into the same 3D object.
3. Write each pixel's 3D cluster label (`pix_label3D`) alongside its 2D cluster label (`pix_label2D`).
