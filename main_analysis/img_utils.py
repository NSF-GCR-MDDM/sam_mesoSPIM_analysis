

from scipy.ndimage import median_filter,gaussian_filter, binary_propagation
from astropy.stats import sigma_clip, mad_std
import numpy as np
import astropy.units as u
import ccdproc as ccdp
from scipy import ndimage
from skimage import morphology
from sklearn.cluster import DBSCAN

def combineDarks(darks,sigma_thresh=5):
    dark_ccds = [ccdp.CCDData(darks[i], unit=u.adu) for i in range(darks.shape[0])]
    combined_dark_ccd = ccdp.combine(dark_ccds, method='average', sigma_clip=True, 
                                     sigma_clip_low_thresh=sigma_thresh, sigma_clip_high_thresh=sigma_thresh, 
                                     sigma_clip_func=np.ma.median, 
                                     sigma_clip_dev_func=mad_std)
    dark_frame = combined_dark_ccd.data.astype(np.float32)
    del dark_ccds
    return dark_frame

#Applies a 3x3 median filter to find points more than 5 sigma (noise determined via mad_std)
# and additionally requires these points to be more than 'threshold' above all surrounding neighbors.
#
# Returns a cleaned copy of the img plus the number of tagged hot pixels
def removeHotPixels_medianSpike(img, nSigma=5, threshold=100):
  local_med = median_filter(img,size=3)
  residual = img - local_med
  noise = mad_std(residual, ignore_nan=True)

  center = img[1:-1, 1:-1].astype(np.float32)
  spike_inner = (
      (center - img[:-2, 1:-1].astype(np.float32) > threshold) &
      (center - img[2:, 1:-1].astype(np.float32) > threshold) &
      (center - img[1:-1, :-2].astype(np.float32) > threshold) &
      (center - img[1:-1, 2:].astype(np.float32) > threshold) &
      (center - img[:-2, :-2].astype(np.float32) > threshold) &
      (center - img[:-2, 2:].astype(np.float32) > threshold) &
      (center - img[2:, :-2].astype(np.float32) > threshold) &
      (center - img[2:, 2:].astype(np.float32) > threshold)
  )
  
  hot_inner = ( (residual[1:-1, 1:-1] > nSigma * noise) & spike_inner )
  #For debugging
  #hot_inner = residual[1:-1,1:-1] > nSigma * noise
  #hot_inner = spike_inner

  hot_mask = np.zeros_like(img, dtype=bool)
  hot_mask[1:-1, 1:-1] = hot_inner

  hot_ys, hot_xs = np.where(hot_mask)
  hot_pixels = list(zip(hot_xs, hot_ys))

  cleaned = img.copy()
  cleaned[hot_mask] = local_med[hot_mask]

  return np.array(cleaned), hot_pixels

def estimateBackground(frame,median_filter_kernel=31,gaussian_filter_sigma=30,downsample=1):
  #Stack, calculate bg, subtract
  frame = frame.astype(np.float32, copy=False)

  if downsample > 1:
    small = frame[::downsample, ::downsample]
    median = ndimage.median_filter(small, size=median_filter_kernel)
    bg_small = ndimage.gaussian_filter(median, sigma=gaussian_filter_sigma)
    bg = ndimage.zoom(bg_small, downsample, order=1)[:frame.shape[0], :frame.shape[1]]
  else:
    median = median_filter(frame, size=median_filter_kernel)
    bg = gaussian_filter(median, sigma=gaussian_filter_sigma)
  return bg

def computeThresholdMask(subtracted_frame,low,high,min_seed_size=1):
  #Equivalent to a hysteresis threshold but with additional requirements on seed size
  low_mask = subtracted_frame > low
  high_mask = subtracted_frame > high

  if min_seed_size > 1:
    high_mask = morphology.remove_small_objects(high_mask, min_size=min_seed_size)

  threshold_mask = binary_propagation(high_mask, mask=low_mask)
  #Add images to dict
  return threshold_mask.astype(np.bool_)

def getClustersDBSCAN(threshold_mask,eps=7, min_samples=5):
  coords = np.column_stack(np.nonzero(threshold_mask))
  if len(coords) == 0:
    return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int)
  
  #Look up to 7 pix away for points, require minimum of 5 samples within eps=7 to consider it a cluster.
  db = DBSCAN(eps=eps, min_samples=min_samples).fit(coords)
  labels = db.labels_

  #Keep clustered pixels
  keep_mask = labels >= 0
  coords_kept = coords[keep_mask] #coordinates to integrate
  labels_kept = labels[keep_mask] #labels of those coordinates (which cluster they belong too)
  '''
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
  '''
  return coords_kept,labels_kept

def dilateClusters(coords,labels,shape,dilate_size=1):
  h, w = shape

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

def interpolateBgnds(img,bgnd_mask,sigma=40):
  # Blur only valid pixels via normalized convolution
  smoothed_frame = img.copy()
  smoothed_frame[~bgnd_mask] = 0
  blurred_vals = ndimage.gaussian_filter(smoothed_frame, sigma=sigma)
  blurred_weights = ndimage.gaussian_filter(bgnd_mask.astype(np.float32), sigma=sigma)
  interp_frame = np.divide(
    blurred_vals,
    blurred_weights,
    out=np.zeros_like(blurred_vals),
    where=blurred_weights > 0
  )
  '''
  interp_frame_x = img.copy()
  for i,row in enumerate(smoothed_frame):
    xs = np.arange(0,len(row))
    valid_xs = xs[bgnd_mask[i,:]]
    valid_vals = row[bgnd_mask[i,:]]
    missing_xs = xs[~bgnd_mask[i,:]]
    missing_vals = np.interp(missing_xs,valid_xs,valid_vals)
    interp_frame_x[i, ~bgnd_mask[i,:]] = missing_vals

  interp_frame_y = img.copy()
  for j, col in enumerate(smoothed_frame.T):
    ys = np.arange(len(col))
    valid_ys = ys[bgnd_mask[:, j]]
    valid_vals = col[bgnd_mask[:, j]]
    missing_ys = ys[~bgnd_mask[:, j]]
    missing_vals = np.interp(missing_ys, valid_ys, valid_vals)
    interp_frame_y[~bgnd_mask[:, j], j] = missing_vals

  interp_frame = (interp_frame_x + interp_frame_y)/2.
  '''
  return interp_frame

def filterClustersByThreshold(coords,labels,img,threshold=750):

  unique_labels = np.unique(labels)
  unique_labels = unique_labels[unique_labels >= 0]

  keep_labels = []

  for lab in unique_labels:
    mask = (labels == lab)
    cluster_coords = coords[mask]
    rows = cluster_coords[:,0]
    cols = cluster_coords[:,1]

    cluster_sum = np.sum(img[rows, cols])

    if cluster_sum >= threshold:
      keep_labels.append(lab)

  keep_mask = np.isin(labels, keep_labels)

  coords = coords[keep_mask]
  labels = labels[keep_mask]
  return coords,labels

def filterClustersByMaxSize(coords,labels,max_cluster_size=500):
  #Max cluster size cut
  if max_cluster_size > 0:
    unique_labels = np.unique(labels)
    cluster_sizes = []

    for i,label in enumerate(unique_labels):
      cluster_points = (labels == label)
      cluster_sizes.append(cluster_points.sum())
    cluster_sizes = np.array(cluster_sizes)
    
    valid_cluster_labels = unique_labels[(cluster_sizes<=max_cluster_size)] 
    min_size_mask = np.isin(labels, valid_cluster_labels)
    coords = coords[min_size_mask]
    labels = labels[min_size_mask]
  return coords,labels