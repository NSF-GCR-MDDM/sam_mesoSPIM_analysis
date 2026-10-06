# mesoSPIM Analysis

Analysis tools for identifying and reconstructing fluorescence tracks in mesoSPIM image stacks. The pipeline is primarily designed for color-center imaging in LiF, but the image-processing tools are generally applicable to fluorescence image stacks.

Analysis-specific settings are stored in config files.

The general analysis approach is:

## Calculate metadata

1. Estimate image backgrounds and noise levels to identify good frames and fiducial regions for analysis.

## 2D cluster finding

1. (Optional) Dark-frame subtraction.
2. Identify and remove hot pixels.
3. Estimate and subtract image backgrounds.
4. Identify candidate clusters using hysteresis thresholding and dilate the resulting cluster masks.
5. Reject clusters occurring in only a single z slice.
6. Mask surviving clusters and interpolate the local background beneath them.
7. Calculate 2D cluster properties:
   - integrated brightness
   - peak brightness
   - track length
   - x/y extent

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
3. Calculate 3D cluster properties:
   - integrated brightness
   - peak brightness
   - track length
   - volume
   - x/y/z extent
   - intensity-weighted position
4. Retain the properties of the constituent 2D clusters for comparison with the reconstructed 3D object.
