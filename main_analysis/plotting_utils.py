import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
from astropy.stats import mad_std
from scipy import ndimage
from skimage.segmentation import find_boundaries
from scipy import ndimage

def plot_image(image):
    grid = pv.ImageData()
    grid.dimensions = (image.shape[1], image.shape[0], 1)
    grid.point_data["values"] = image.flatten(order="F")
    warped = grid.warp_by_scalar("values")
    plotter = pv.Plotter()
    plotter.add_mesh(warped, cmap="inferno",
                     clim=(np.percentile(image, 1), np.percentile(image, 99)),
                     show_scalar_bar=True)
    plotter.show_axes()
    plotter.show_bounds(axes_ranges=None, show_zaxis=True)
    plotter.show()

def plot_max_profile(raw, dark_subtracted, cleaned):
    plt.figure(figsize=(20, 4))
    plt.plot(raw.max(axis=1) - np.median(raw), linewidth=0.5, label="raw")
    plt.plot(dark_subtracted.max(axis=1) - np.median(dark_subtracted), linewidth=0.5, label="dark subtracted")
    plt.plot(cleaned.max(axis=1) - np.median(cleaned), linewidth=0.5, label="cleaned")
    plt.xlabel("Row (y)")
    plt.ylabel("Max pixel value (median subtracted)")
    plt.legend()
    plt.tight_layout()
    plt.show()

def estimate_neighbor_variation(img):
    diffs = np.array([
        img[1:-1, 1:-1] - img[:-2, 1:-1],
        img[1:-1, 1:-1] - img[2:, 1:-1],
        img[1:-1, 1:-1] - img[1:-1, :-2],
        img[1:-1, 1:-1] - img[1:-1, 2:],
    ])
    variation = mad_std(diffs, ignore_nan=True)
    
    plt.figure(figsize=(10, 4))
    plt.hist(diffs.flatten(), bins=200, range=(-1000, 1000))
    plt.axvline(variation, color='r', label=f'MAD std: {variation:.1f}')
    plt.axvline(-variation, color='r')
    plt.xlabel("Neighbor difference (ADC)")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    return variation

def showPlots(plot_images):
  frameNum = plot_images.get("frameNum", None)

  raw = plot_images.get("raw", None)
  dark_sub = plot_images.get("dark_subtracted", None)
  hot_pixel_corr = plot_images.get("hot_pix_corrected", None)
  bgnd = plot_images.get("bgnd_estimate", None)
  bgnd_sub_image = plot_images.get("bgnd_estimate_subtracted", None)
  threshold_mask = plot_images.get("threshold_mask", None)
  background_mask = plot_images.get("background_mask", None)
  interp_bgnd_frame = plot_images.get("interp_bgnd_frame", None)
  final = plot_images.get("final", None)
  coords = plot_images.get("coords", None)
  labels = plot_images.get("labels", None)

  outline_mask = None
  if raw is not None and coords is not None and labels is not None and len(coords) > 0:
    outline_mask = np.zeros(raw.shape, dtype=bool)
    outline_mask[coords[:,0], coords[:,1]] = True
    outline_mask = ndimage.binary_dilation(
      outline_mask,
      structure=np.ones((9, 9), dtype=bool)
    )

  fig, axs = plt.subplots(2, 5, figsize=(12, 6))

  # ---------- Row 1 ----------
  if raw is not None:
    #vmin = np.nanpercentile(raw, 30)
    vmin=0
    vmax = np.nanpercentile(raw, 99)
    axs[0,0].imshow(raw, vmin=vmin, vmax=vmax, cmap="gray")
  axs[0,0].set_title("Raw")

  if dark_sub is not None:
    vmin = np.nanpercentile(raw, 0)
    vmin=0
    vmax = np.nanpercentile(raw, 99)
    axs[0,1].imshow(dark_sub, vmin=vmin, vmax=vmax, cmap="gray")
  axs[0,1].set_title("Dark-subtracted")

  if hot_pixel_corr is not None:
    vmin = np.nanpercentile(hot_pixel_corr, 0)
    vmax = np.nanpercentile(hot_pixel_corr, 99)
    axs[0,2].imshow(hot_pixel_corr, vmin=vmin, vmax=vmax, cmap="gray")
  axs[0,2].set_title("Hot-pix corrected")

  if bgnd is not None:
    axs[0,3].imshow(
      bgnd,
      vmin=np.nanpercentile(bgnd, 1),
      vmax=np.nanpercentile(bgnd, 99.9),
      cmap="gray"
    )
  axs[0,3].set_title("Bgnd")

  if bgnd_sub_image is not None:
    bgnd_noise = mad_std(bgnd_sub_image, ignore_nan=True)
    axs[0,4].imshow(
      bgnd_sub_image,
      vmin=4 * bgnd_noise,
      vmax=6 * bgnd_noise,
      cmap="gray"
    )
  axs[0,4].set_title("Bgnd-subtracted")

  # ---------- Row 2 ----------
  if threshold_mask is not None:
    axs[1,0].imshow(threshold_mask, cmap="gray")
  axs[1,0].set_title("Threshold Mask")

  if threshold_mask is not None:
    axs[1,1].imshow(threshold_mask, cmap="gray")
    if outline_mask is not None:
      axs[1,1].contour(
        outline_mask.astype(float),
        levels=[0.5],
        colors="red",
        linewidths=1.5
      )
  axs[1,1].set_title("Clustered on threshold")

  if hot_pixel_corr is not None and background_mask is not None:
    display = hot_pixel_corr.copy()
    display[~background_mask] = 0

    axs[1,2].imshow(
      display,
      vmin=np.nanpercentile(hot_pixel_corr, 0),
      vmax=np.nanpercentile(hot_pixel_corr, 99),
      cmap="gray"
    )
  axs[1,2].set_title("Signal masked")

  if hot_pixel_corr is not None and interp_bgnd_frame is not None:
    axs[1,3].imshow(
      interp_bgnd_frame,
      vmin=np.nanpercentile(hot_pixel_corr, 0),
      vmax=np.nanpercentile(hot_pixel_corr, 99),
      cmap="gray"
    )
  axs[1,3].set_title("Interpolated bgnd")

  if final is not None:
    positive = final[final > 0]

    if len(positive) > 0:
      vmin = 0
      vmax = np.nanpercentile(positive, 99.5)
    else:
      vmin = 0
      vmax = 1

    axs[1,4].imshow(final, vmin=vmin, vmax=vmax, cmap="gray")

    if outline_mask is not None:
      axs[1,4].contour(
        outline_mask.astype(float),
        levels=[0.5],
        colors="red",
        linewidths=1.5
      )
  axs[1,4].set_title("Final")

  for ax in axs.flat:
    ax.axis("off")
    ax.set_xlim(500, 2000)
    ax.set_ylim(2000, 500)

  fig.suptitle(f"Frame {frameNum}")
  plt.tight_layout()
  plt.savefig("all.png",dpi=300,bbox_inches="tight")
  plt.show()

  # ---------- Separate raw clustered view ----------
  if raw is not None and outline_mask is not None:
    fig, ax = plt.subplots(figsize=(6, 6))

    vmin = np.nanpercentile(raw, 30)
    vmax = np.nanpercentile(raw, 99)

    ax.imshow(raw, vmin=vmin, vmax=vmax, cmap="gray")
    ax.contour(
      outline_mask.astype(float),
      levels=[0.5],
      colors="red",
      linewidths=1.5
    )

    ax.set_title(f"Clustered on raw: Frame {frameNum}")
    ax.axis("off")
    ax.set_xlim(500, 2000)
    ax.set_ylim(2000, 500)

    plt.tight_layout()
    plt.savefig("breakout.png",dpi=300,bbox_inches="tight")
    plt.show()


def plotClusterBrightnessHistogram(coords, labels, img, bins=100, log=True):
  """
  coords: (N,2) array of (row,col)
  labels: (N,) cluster labels (same length as coords)
  img: background-subtracted image (the one you're integrating from)
  """

  if coords is None or len(coords) == 0:
    print("No coords to histogram")
    return

  unique_labels = np.unique(labels)
  unique_labels = unique_labels[unique_labels >= 0]  # skip noise if -1 exists

  cluster_sums = []

  for lab in unique_labels:
    mask = (labels == lab)
    cluster_coords = coords[mask]

    rows = cluster_coords[:,0]
    cols = cluster_coords[:,1]

    cluster_sum = np.sum(img[rows, cols])
    cluster_sums.append(cluster_sum)

  cluster_sums = np.array(cluster_sums)

  plt.figure(figsize=(6,5))
  if log:
    plt.hist(cluster_sums, bins=bins, log=True)
  else:
    plt.hist(cluster_sums, bins=bins)

  plt.xlabel("Integrated cluster brightness")
  plt.ylabel("Counts")
  plt.title("Cluster brightness distribution")
  plt.tight_layout()
  plt.show()