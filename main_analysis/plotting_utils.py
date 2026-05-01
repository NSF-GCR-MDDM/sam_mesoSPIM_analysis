import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
from astropy.stats import mad_std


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

def showPlots(frameNum,
              raw=None,
              dark_sub=None,
              hot_pixel_corr=None,
              bgnd=None,
              bgnd_sub_image=None,
              threshold_mask=None,
              coords=None,
              labels=None,
              background_mask=None,
              interp_bgnd_frame=None,
              kept_coords = None,
              kept_labels = None):

  fig, axs = plt.subplots(2, 5, figsize=(12,6))

  # ---------- Row 1 ----------
  if raw is not None:
    vmin = np.nanpercentile(raw, 1)
    vmax = np.nanpercentile(raw, 99.9)
    axs[0,0].imshow(raw, vmin=vmin, vmax=vmax, cmap="gray")
  axs[0,0].set_title("Raw")

  if dark_sub is not None:
    vmin = np.nanpercentile(dark_sub, 1)
    vmax = np.nanpercentile(dark_sub, 99.9)
    axs[0,1].imshow(dark_sub, vmin=vmin, vmax=vmax, cmap="gray")
  axs[0,1].set_title("Dark-subtracted")

  if hot_pixel_corr is not None:
    vmin = np.nanpercentile(hot_pixel_corr, 1)
    vmax = np.nanpercentile(hot_pixel_corr, 99.9)
    axs[0,2].imshow(hot_pixel_corr, vmin=vmin, vmax=vmax, cmap="gray")
  axs[0,2].set_title("Hot pixel corrected")

  if bgnd is not None:
    axs[0,3].imshow(bgnd,
                    vmin=np.nanpercentile(bgnd, 1),
                    vmax=np.nanpercentile(bgnd, 99.9),
                    cmap="gray")
  axs[0,3].set_title("Bgnd")

  if bgnd_sub_image is not None:
    axs[0,4].imshow(bgnd_sub_image,
                    vmin=0,
                    vmax=np.nanpercentile(bgnd_sub_image, 99.9),
                    cmap="gray")
  axs[0,4].set_title("Bgnd-subtracted")

  # ---------- Row 2 ----------
  if threshold_mask is not None:
    axs[1,0].imshow(threshold_mask, cmap="gray")
  axs[1,0].set_title("Thresholded")

  colors = np.array([
    "tab:blue","tab:orange","tab:green","tab:red","tab:purple",
    "tab:brown","tab:pink","tab:olive","tab:cyan","gold",
    "lime","teal","navy"
  ])

  axs[1,1].imshow(threshold_mask, cmap="gray") if threshold_mask is not None else None
  if coords is not None and len(coords) > 0:
    cluster_colors = colors[labels % len(colors)]
    axs[1,1].scatter(coords[:,1], coords[:,0], s=0.11,
                     c=cluster_colors, alpha=0.4)
  axs[1,1].set_title("Clustered")

  if bgnd_sub_image is not None and background_mask is not None:
    display = bgnd_sub_image.copy()
    display[~background_mask] = 0  # signal pixels → black
    axs[1,2].imshow(display,
                  vmin=0,
                  vmax=np.nanpercentile(bgnd_sub_image, 99.9),
                  cmap="gray")
    axs[1,2].set_title("Bgnd mask (signal=black)")

  if interp_bgnd_frame is not None:
    axs[1,3].imshow(interp_bgnd_frame,
                    vmin=np.nanpercentile(interp_bgnd_frame, 1),
                    vmax=np.nanpercentile(interp_bgnd_frame, 99.9),
                    cmap="gray")
  axs[1,3].set_title("Interpolated bgnd")

  axs[1,4].imshow(bgnd_sub_image, cmap="gray") if threshold_mask is not None else None
  if kept_coords is not None and len(kept_coords) > 0:
    cluster_colors = colors[kept_labels % len(colors)]
    axs[1,4].scatter(kept_coords[:,1], kept_coords[:,0], s=0.11,
                     c=cluster_colors, alpha=0.4)
  axs[1,4].set_title("Final")

  # ---------- formatting ----------
  for ax in axs.flat:
    ax.axis("off")
    ax.set_xlim(500,2000)
    ax.set_ylim(2000,500)

  fig.suptitle(f"Frame {frameNum}")
  plt.tight_layout()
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