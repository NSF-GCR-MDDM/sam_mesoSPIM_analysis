import uproot as up
import numpy as np
import matplotlib.pyplot as plt
import h5py
import sys
import os

#Parse arguments - intensity, cluster #
intensity = int(sys.argv[1])
cluster_num = int(sys.argv[2])
if len(sys.argv)==4:
  images_filename = sys.argv[3]
else:
  images_filename = f"outputs/processed_images_{intensity}.h5"
clusters_filename = f"outputs/ref_clusters_{intensity}.root"

#Load cluster root file into df or np array
with up.open(clusters_filename) as f:
  tree = f["clusters"]
  arrays = tree.arrays(
      ["centroid_x", "centroid_y", "pixel_x", "pixel_y"],
      library="ak"
    )
  n_clusters = len(arrays["centroid_x"])

  if cluster_num < 0 or cluster_num >= n_clusters:
    print(f"cluster_idx={cluster_num} is out of range for {n_clusters} clusters")
    sys.exit()

  centroid_x = float(arrays["centroid_x"][cluster_num])
  centroid_y = float(arrays["centroid_y"][cluster_num])
  print(centroid_x,centroid_y)
  pixel_x = np.asarray(arrays["pixel_x"][cluster_num], dtype=np.float32)
  pixel_y = np.asarray(arrays["pixel_y"][cluster_num], dtype=np.float32)

#Open images h5 file
with h5py.File(images_filename, "r") as f:
  raw_images = f["raw"][:]
  subtracted_images = f["subtracted"][:]

if raw_images.shape != subtracted_images.shape:
  print("raw and subtracted image stacks do not match")
  sys.exit()

n_frames = raw_images.shape[0]

#Create window with two plots: Raw image, subtracted image. Overlay coords on top. Left/right arrows will advance through h5 images. We want to great a window showing 50 px within the centroid of the cluster
padding_pix = 50
frame_idx =0

fig, axs = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
cmin = np.percentile(raw_images[0],5)
cmax = np.percentile(raw_images[0],99)

def redraw():
  axs[0].clear()
  axs[1].clear()

  raw_img = raw_images[frame_idx]
  sub_img = subtracted_images[frame_idx]

  cx = int(round(centroid_x))
  cy = int(round(centroid_y))

  ymin = max(0, cy - padding_pix)
  ymax = min(raw_img.shape[0], cy + padding_pix + 1)
  xmin = max(0, cx - padding_pix)
  xmax = min(raw_img.shape[1], cx + padding_pix + 1)

  axs[0].imshow(raw_img, cmap="gray", vmin=cmin, vmax=cmax)
  axs[0].scatter(pixel_x, pixel_y, s=1, c="tab:red", alpha=0.8)
  axs[0].set_xlim(xmin, xmax)
  axs[0].set_ylim(ymax, ymin)

  axs[1].imshow(sub_img, cmap="gray", vmin=cmin, vmax=cmax)
  axs[1].scatter(pixel_x, pixel_y, s=1, c="tab:red", alpha=0.8)
  axs[1].set_xlim(xmin, xmax)
  axs[1].set_ylim(ymax, ymin)

  fig.canvas.draw_idle()

def on_key(event):
  global frame_idx

  if event.key == "right":
    frame_idx = min(frame_idx + 1, n_frames - 1)
    redraw()
  elif event.key == "left":
    frame_idx = max(frame_idx - 1, 0)
    redraw()
  elif event.key == "q":
    plt.close(fig)

fig.canvas.mpl_connect("key_press_event", on_key)
redraw()
plt.show()
