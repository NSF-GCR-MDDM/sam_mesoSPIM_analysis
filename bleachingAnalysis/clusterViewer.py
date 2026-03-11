import uproot as up
import numpy as np
import matplotlib.pyplot as plt
import h5py
import sys

#Parse arguments - intensity, cluster #
intensity = int(sys.argv[1])
cluster_num = int(sys.argv[2])
if len(sys.argv)==4:
  images_filename = sys.argv[3]
else:
  images_filename = f"outputs/processed_images_{intensity}.h5"
clusters_filename = f"outputs/ref_clusters_{intensity}.root"

#Load cluster root file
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
  print(f"{centroid_x:.2f},{centroid_y:.2f}")
  pixel_x = np.asarray(arrays["pixel_x"][cluster_num], dtype=np.float32)
  pixel_y = np.asarray(arrays["pixel_y"][cluster_num], dtype=np.float32)

#Open images h5 file
with h5py.File(images_filename, "r") as f:
  raw_images = f["raw"][:]
  subtracted_images = f["subtracted"][:]
n_frames = raw_images.shape[0]

#Cut out sections to display
padding_pix = 100
cx = int(round(centroid_x))
cy = int(round(centroid_y))

ymin = max(0, cy - padding_pix)
ymax = min(raw_images.shape[1], cy + padding_pix + 1)
xmin = max(0, cx - padding_pix)
xmax = min(raw_images.shape[2], cx + padding_pix + 1)

raw_images = raw_images[:, ymin:ymax, xmin:xmax]
subtracted_images = subtracted_images[:, ymin:ymax, xmin:xmax]

#Update cluster coords
pixel_x = pixel_x - xmin
pixel_y = pixel_y - ymin
centroid_x = centroid_x - xmin
centroid_y = centroid_y - ymin

#Precalculate integrals for all frames
coords = np.column_stack((pixel_y.astype(int), pixel_x.astype(int)))
raw_integrals = []
subtracted_integrals = []
for iframe in range(n_frames):
  raw_img = raw_images[iframe]
  sub_img = subtracted_images[iframe]
  raw_integrals.append(np.sum(raw_img[coords[:, 0], coords[:, 1]]))
  subtracted_integrals.append(np.sum(sub_img[coords[:, 0], coords[:, 1]]))
raw_integrals = np.array(raw_integrals)
subtracted_integrals = np.array(subtracted_integrals)

#Make clusters mask
mask = np.zeros_like(raw_images[0], dtype=bool)
mask[coords[:, 0], coords[:, 1]] = True

#Create window with two plots: Raw image, subtracted image. Overlay coords on top. Left/right arrows will advance through h5 images. We want to great a window showing 50 px within the centroid of the cluster
frame_idx =0

fig, axs = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
cmin = np.percentile(raw_images,20)
cmax = np.percentile(raw_images,99.7)

def redraw():
  axs[0,0].clear()
  axs[0,1].clear()
  axs[1,0].clear()
  axs[1,1].clear()

  raw_img = raw_images[frame_idx]
  sub_img = subtracted_images[frame_idx]

  axs[0,0].imshow(raw_img, cmap="gray", vmin=cmin, vmax=cmax)
  axs[0,0].contour(mask.astype(float), levels=[0.5], colors="tab:red", linewidths=1)
  axs[0,0].set_title("Raw")

  axs[0,1].imshow(sub_img, cmap="gray", vmin=cmin, vmax=cmax)
  axs[0,1].contour(mask.astype(float), levels=[0.5], colors="tab:red", linewidths=1)
  axs[0,1].set_title("Subtracted")

  axs[1,0].plot(np.arange(n_frames), raw_integrals)
  axs[1,0].axvline(frame_idx, linestyle="--")
  axs[1,0].set_xlabel("Frame number")
  axs[1,0].set_ylabel("Integral")
  axs[1,0].set_title("Raw integral over coords")

  axs[1,1].plot(np.arange(n_frames), subtracted_integrals)
  axs[1,1].axvline(frame_idx, linestyle="--")
  axs[1,1].set_xlabel("Frame number")
  axs[1,1].set_ylabel("Integral")
  axs[1,1].set_title("Subtracted integral over coords")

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
