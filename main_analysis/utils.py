import os
import tifffile as tiff
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import morphology
from sklearn.cluster import DBSCAN
import uproot as up
import awkward as ak
import h5py

def geTifFilesInFolder(folder):
  fnames = [os.path.join(folder,i) for i in os.listdir(folder) if i.endswith(".tif")]
  fnames.sort()
  files = []
  for fname in fnames:
    files.append(np.asarray(tiff.imread(fname)))
  return files

def getNoiseParams(img, frac=0.55):
  cutoff = np.percentile(img, 100*frac)
  vals = img[img <= cutoff]

  if len(vals) == 0:
    return None

  mean = np.mean(vals)
  rms = np.std(vals)
  mean_err = rms / np.sqrt(len(vals))

  return {
    "mean": mean,
    "rms": rms,
    "mean_err": mean_err
  }

def getNoiseParams_old(img,nBins=2**16-1,minVal=0,maxVal=2**16-1):
  hist,edges = np.histogram(img,bins=nBins,range=(minVal,maxVal))
  centers = 0.5 * (edges[:-1] + edges[1:])
  
  #Get max bin, value
  imax = np.argmax(hist)
  max_val = hist[imax]

  #Get FWHM, RMS
  half_max = max_val/2.
  left_edge = imax
  while left_edge > 0 and hist[left_edge] >= half_max:
    left_edge -= 1
  dy = max_val - hist[left_edge]
  dx = imax - left_edge
  slope = dy/float(dx) #y = mx + b -> hist[left_edge] = m*left_edge + b -> b = hist[left_edge] - m*left_edge
  b = hist[left_edge] - left_edge*slope
  left_FWHM = (half_max - b)/slope #(y-b)/m = x
  left_FWHM = centers[0] + left_FWHM * (centers[1] - centers[0]) #Convert from bins to x-values. Typically not needed, but if use passes in larger bins we'd need this correction

  right_edge = imax
  while right_edge < len(hist) - 1 and hist[right_edge] >= half_max:
    right_edge += 1
  dy = max_val - hist[right_edge]
  dx = imax - right_edge
  slope = dy/float(dx)
  b = hist[right_edge] - right_edge*slope
  right_FWHM = (half_max - b)/slope
  right_FWHM = centers[0] + right_FWHM * (centers[1] - centers[0])

  FWHM = right_FWHM - left_FWHM
  rms = FWHM/2.355
  
  #Get arrays of counts, edges between left and right quarter_maxes
  w = hist[left_edge+1:right_edge]
  x = centers[left_edge+1:right_edge]

  #Calculate mean
  if np.sum(w) <= 0:
    return None
  mean = np.sum(x * w) / (np.sum(w))

  #Calculate mean error
  N_eff = (w.sum()**2) / (np.sum(w**2))
  stderr = rms / np.sqrt(N_eff)

  #Return mean, RMS, hist counts, and edges
  return {"mean":mean,"rms":rms,"mean_err":stderr,"hist":hist,"edges":edges}

def plotImg(img,minPercentile=1,maxPercentile=99,title=""):
  fig, ax = plt.subplots(figsize=(7,4), constrained_layout=True)
  vmin = np.percentile(img, 1)
  vmax = np.percentile(img, 99)
  ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
  ax.set_title(title)
  ax.axis("off")

def computeBackground(theta):
  frame = theta[0]
  median_filter_kernel = theta[1]
  gaussian_filter_sigma = theta[2]
  downsample = theta[3]

  #Stack, calculate bg, subtract
  frame = frame.astype(np.float32, copy=False)

  if downsample > 1:
    small = frame[::downsample, ::downsample]
    median = ndimage.median_filter(small, size=median_filter_kernel)
    bg_small = ndimage.gaussian_filter(median, sigma=gaussian_filter_sigma)
    bg = ndimage.zoom(bg_small, downsample, order=1)[:frame.shape[0], :frame.shape[1]]
  else:
    median = ndimage.median_filter(frame, size=median_filter_kernel)
    bg = ndimage.gaussian_filter(median, sigma=gaussian_filter_sigma)
  return bg

def computeThresholdMask(subtracted_frame,low_percentile,high_percentile,min_seed_size=4):
  #Threshold
  low = np.percentile(subtracted_frame, low_percentile) 
  high = np.percentile(subtracted_frame, high_percentile)

  #Equivalent to a hysteresis threshold but with additional requirements on seed size
  low_mask = subtracted_frame > low
  high_mask = subtracted_frame > high
  clean_seeds = morphology.remove_small_objects(high_mask, min_size=min_seed_size)
  threshold_mask = ndimage.binary_propagation(clean_seeds, mask=low_mask)
  
  #Add images to dict
  return threshold_mask.astype(np.bool_)
  
def getClustersDBSCAN(threshold_mask,min_cluster_size = 20,eps=7, min_samples=5):
  coords = np.column_stack(np.nonzero(threshold_mask))

  #Look up to 7 pix away for points, require minimum of 5 samples within eps=7 to consider it a cluster.
  db = DBSCAN(eps=eps, min_samples=min_samples).fit(coords)
  labels = db.labels_

  #Keep clustered pixels
  keep_mask = labels >= 0
  coords_kept = coords[keep_mask] #coordinates to integrate
  labels_kept = labels[keep_mask] #labels of those coordinates (which cluster they belong too)

  #Get unique clusters
  unique_labels = np.unique(labels_kept)
  cluster_sizes = []

  #Count # of points in each cluster
  for i,label in enumerate(unique_labels):
    cluster_points = (labels_kept == label)
    cluster_sizes.append(cluster_points.sum())
  cluster_sizes = np.array(cluster_sizes)

  #Filter clusters by size
  valid_cluster_labels = unique_labels[(cluster_sizes>=min_cluster_size)] 
  min_size_mask = np.isin(labels_kept, valid_cluster_labels)
  coords_kept = coords_kept[min_size_mask]
  labels_kept = labels_kept[min_size_mask]

  return coords_kept,labels_kept

def dilateClusters(coords,labels,h=4096,w=2304,dilate_size=2):
  unique_labels = np.unique(labels)

  #Extend coords by dilate_size pixels in all directions for each cluster separately
  coords_kept_dilated = []
  labels_kept_dilated = []

  for label in unique_labels:
    cluster_coords = coords[labels == label]

    ymin = max(0, np.min(cluster_coords[:, 0]) - dilate_size)
    ymax = min(h, np.max(cluster_coords[:, 0]) + dilate_size + 1)
    xmin = max(0, np.min(cluster_coords[:, 1]) - dilate_size)
    xmax = min(w, np.max(cluster_coords[:, 1]) + dilate_size + 1)

    cluster_mask = np.zeros((ymax - ymin, xmax - xmin), dtype=bool)
    cluster_mask[cluster_coords[:, 0] - ymin, cluster_coords[:, 1] - xmin] = True
    cluster_mask = ndimage.binary_dilation(cluster_mask, structure=np.ones((2*dilate_size+1, 2*dilate_size+1), dtype=bool))

    cluster_coords_dilated = np.column_stack(np.nonzero(cluster_mask))
    cluster_coords_dilated[:, 0] += ymin
    cluster_coords_dilated[:, 1] += xmin
    cluster_labels_dilated = np.full(len(cluster_coords_dilated), label)

    coords_kept_dilated.append(cluster_coords_dilated)
    labels_kept_dilated.append(cluster_labels_dilated)

  if len(coords_kept_dilated) > 0:
    coords = np.vstack(coords_kept_dilated)
    labels = np.concatenate(labels_kept_dilated)
  else:
    coords = np.empty((0, 2), dtype=int)
    labels = np.empty((0,), dtype=int)

  return coords, labels


def writeClustersToROOT(output_path, coords_kept, labels_kept, img_sub, img_raw):
    unique_labels = np.unique(labels_kept)
    
    # Per-cluster scalar arrays
    centroid_x, centroid_y, cluster_sum, cluster_sum_raw, cluster_size = [], [], [], [], []
    # Per-cluster jagged arrays
    pixel_xs, pixel_ys, pixel_is = [], [], []
    
    for label in unique_labels:
        mask = (labels_kept == label)
        pts = coords_kept[mask]
        vals_sub = img_sub[pts[:,0], pts[:,1]]
        vals_raw = img_raw[pts[:,0], pts[:,1]]
        
        pixel_xs.append(pts[:,1].astype(np.float32))
        pixel_ys.append(pts[:,0].astype(np.float32))
        pixel_is.append(vals_sub.astype(np.float32))
        
        w = vals_sub / vals_sub.sum()
        centroid_x.append(float(np.sum(pts[:,1] * w)))
        centroid_y.append(float(np.sum(pts[:,0] * w)))
        cluster_sum.append(float(vals_sub.sum()))
        cluster_sum_raw.append(float(vals_raw.sum()))
        cluster_size.append(int(mask.sum()))
    
    with up.recreate(output_path) as f:
        f["clusters"] = {
            "centroid_x": np.array(centroid_x, dtype=np.float32),
            "centroid_y": np.array(centroid_y, dtype=np.float32),
            "cluster_sum": np.array(cluster_sum, dtype=np.float32),
            "cluster_sum_raw": np.array(cluster_sum_raw, dtype=np.float32),
            "cluster_size": np.array(cluster_size, dtype=np.int32),
            "pixel_x": ak.Array(pixel_xs),
            "pixel_y": ak.Array(pixel_ys),
            "pixel_i": ak.Array(pixel_is),
        }

def writeImagesToHDF5(output_path, raw_images, subtracted_images, compression="gzip", compression_opts=4):
  raw_images = np.asarray(raw_images)
  subtracted_images = np.asarray(subtracted_images)

  if raw_images.shape != subtracted_images.shape:
    raise ValueError(
      f"raw_images shape {raw_images.shape} does not match "
      f"subtracted_images shape {subtracted_images.shape}"
    )

  with h5py.File(output_path, "w") as f:
    f.create_dataset(
      "raw",
      data=raw_images,
      compression=compression,
      compression_opts=compression_opts
    )
    f.create_dataset(
      "subtracted",
      data=subtracted_images,
      compression=compression,
      compression_opts=compression_opts
    )

def integrateClusters(coords,labels,img):
  unique_labels = np.unique(labels)
  centroid_xs = []
  centroid_ys = []
  integrals = []
  sizes = []
  peak_values = []

  for label in unique_labels:
    mask = (labels == label)
    pts = coords[mask]
    intensities = img[pts[:,0], pts[:,1]]

    integral = intensities.sum()
    size = len(pts[:,0])

    weights = np.clip(intensities, 0, None)

    if weights.sum() == 0:
      centroid_xs.append(np.nan)
      centroid_ys.append(np.nan)
    else:
      w = weights / weights.sum()
      centroid_xs.append(np.sum(pts[:,1] * w))
      centroid_ys.append(np.sum(pts[:,0] * w))

    peak_values.append(intensities.max())
    integrals.append(integral)
    sizes.append(size)

  return unique_labels, centroid_xs, centroid_ys, integrals, sizes, peak_values

def interpolateBgnds(theta):
  frame=theta[0]
  bgnd_mask=theta[1]
  sigma = 25
  
  # Blur only valid pixels via normalized convolution
  smoothed_frame = frame.copy().astype(np.float32)
  smoothed_frame[~bgnd_mask] = 0
  blurred_vals = ndimage.gaussian_filter(smoothed_frame, sigma=sigma)
  blurred_weights = ndimage.gaussian_filter(bgnd_mask.astype(np.float32), sigma=sigma)
  smoothed_frame = blurred_vals / blurred_weights

  interp_frame_x = frame.copy()
  for i,row in enumerate(smoothed_frame):
    xs = np.arange(0,len(row))
    valid_xs = xs[bgnd_mask[i,:]]
    valid_vals = row[bgnd_mask[i,:]]
    missing_xs = xs[~bgnd_mask[i,:]]
    missing_vals = np.interp(missing_xs,valid_xs,valid_vals)
    interp_frame_x[i, ~bgnd_mask[i,:]] = missing_vals

  interp_frame_y = frame.copy()
  for j, col in enumerate(smoothed_frame.T):
    ys = np.arange(len(col))
    valid_ys = ys[bgnd_mask[:, j]]
    valid_vals = col[bgnd_mask[:, j]]
    missing_ys = ys[~bgnd_mask[:, j]]
    missing_vals = np.interp(missing_ys, valid_ys, valid_vals)
    interp_frame_y[~bgnd_mask[:, j], j] = missing_vals

  interp_frame = (interp_frame_x + interp_frame_y)/2.
  return interp_frame