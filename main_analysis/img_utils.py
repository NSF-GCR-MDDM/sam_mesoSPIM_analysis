from scipy.ndimage import median_filter,gaussian_filter, binary_propagation
from astropy.stats import sigma_clip, mad_std
import numpy as np
import astropy.units as u
import ccdproc as ccdp
from scipy import ndimage
from skimage import morphology
from sklearn.cluster import DBSCAN
from photutils.background import Background2D
import h5py
from numba import njit

def combineDarks(darks,sigma_thresh=5):
    dark_ccds = [ccdp.CCDData(darks[i], unit=u.adu) for i in range(darks.shape[0])]
    combined_dark_ccd = ccdp.combine(dark_ccds, method='average', sigma_clip=True, 
                                     sigma_clip_low_thresh=sigma_thresh, sigma_clip_high_thresh=sigma_thresh, 
                                     sigma_clip_func=np.ma.median, 
                                     sigma_clip_dev_func=mad_std)
    dark_frame = combined_dark_ccd.data.astype(np.float32)
    del dark_ccds
    return dark_frame

def makeStackedImages(inp_filename, frameNumbers):
  with h5py.File(inp_filename, "r") as inpFile:
    data = inpFile["data"]

    framey = data.shape[1]
    framex = data.shape[2]

    stack_img = np.zeros((framey, framex), dtype=float)
    nFrames = len(frameNumbers)
    for frameNum in frameNumbers:
      img = data[frameNum, :, :].astype(float)
      stack_img += img

    stack_img /= float(nFrames)
  return stack_img

# Applies a 3x3 median filter to find points more than 5 sigma (noise determined via mad_std)
# and additionally requires these points to be more than 'threshold' above all surrounding neighbors.
#
# Returns a cleaned copy of the img plus tagged hot pixels
def cleanHotPixels_medianSpike(img, nSigma=5, threshold=100):
  img = img.astype(np.float32,copy=False)
  local_med = median_filter(img,size=3)
  residual = img - local_med
  noise = mad_std(residual, ignore_nan=True)

  center = img[1:-1, 1:-1]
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

  hot_mask = np.zeros_like(img, dtype=bool)
  hot_mask[1:-1, 1:-1] = hot_inner
  n_hot_pixels = np.count_nonzero(hot_mask)

  #Replace hot pixels with mean of valid surrounding pixels
  for y,x in np.argwhere(hot_mask):
    neighborhood = img[y-1:y+2,x-1:x+2]
    valid_neighbors = ~hot_mask[y-1:y+2,x-1:x+2]
    img[y,x] = np.mean(neighborhood[valid_neighbors])

  n_hot_pixels = np.count_nonzero(hot_mask)

  return img,n_hot_pixels 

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

#Start on left lowest row. Calculate the median of the first 2*haldwidth pixels. Put this value halfwidth times into a list
#Step through the first 20 pixels. Calculate the mean and sigma in our list. If the pixel value is < reject threshold sigma
#from the mean, add to the list. Put the moving average into an list to replace this line of pixels. If its more, put the mean
#in. Continue, but since we have more than 2x halfwidth, begin dropping earlier values as we add new ones.
@njit(cache=True)
def estimateBgndCMA(frame,halfwidth=30,reject_threshold=4):
  #calculate number rows, number of columns
  nRows,nCols = frame.shape

  row_bgnd = np.zeros(frame.shape,dtype=np.float64)
  #Step over rows
  for row in range(nRows):
    #Preload
    median = np.median(frame[row,0:2*halfwidth])
    samples = np.full(2*halfwidth,median,dtype=np.float64)
    samples[halfwidth:] = frame[row,0:halfwidth]

    mean = np.mean(samples)
    median = np.median(samples)
    sigma = np.std(samples)

    for col in range(nCols):
      if abs(frame[row][col] - median) < reject_threshold*sigma:
        samples[:-1] = samples[1:]
        samples[-1] = frame[row][col]
      else:
        samples[:-1] = samples[1:]
        samples[-1] = median

      #Update mean,sigma
      median = np.median(samples)
      sigma = np.std(samples)
      mean = np.mean(samples)

      row_bgnd[row][col] = mean
    
  col_bgnd = np.zeros(frame.shape,dtype=np.float64)
  #Step over columns
  for col in range(nCols):
    #Preload
    median = np.median(frame[0:2*halfwidth,col])
    samples = np.full(2*halfwidth,median,dtype=np.float64)
    samples[halfwidth:] = frame[0:halfwidth,col]

    mean = np.mean(samples)
    median = np.median(samples)
    sigma = np.std(samples)

    for row in range(nRows):
      if abs(frame[row][col] - median) < reject_threshold*sigma:
        samples[:-1] = samples[1:]
        samples[-1] = frame[row][col]
      else:
        samples[:-1] = samples[1:]
        samples[-1] = median

      #Update mean,sigma
      median = np.median(samples)
      sigma = np.std(samples)
      mean = np.mean(samples)

      col_bgnd[row][col] = mean
  
  bgnd = 0.5*(col_bgnd+row_bgnd)
  return bgnd

#Computes threshold mask
def computeThresholdMask(subtracted_frame,low,high,min_seed_size=1):
  #Equivalent to a hysteresis threshold but with additional requirements on seed size
  low_mask = subtracted_frame > low
  high_mask = subtracted_frame > high

  if min_seed_size > 1:
    high_mask = morphology.remove_small_objects(high_mask, max_size=min_seed_size - 1)

  threshold_mask = binary_propagation(high_mask, mask=low_mask)
  #Add images to dict
  return threshold_mask.astype(np.bool_)

#Clusters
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

  return coords_kept,labels_kept

'''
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

def interpolateBgnds(img, bgnd_mask, sigma=40):
  smoothed_frame = img.copy()
  smoothed_frame[~bgnd_mask] = 0

  blurred_vals = ndimage.gaussian_filter(smoothed_frame, sigma=sigma)
  blurred_weights = ndimage.gaussian_filter(bgnd_mask.astype(np.float32), sigma=sigma)

  interp_estimate = np.divide(
    blurred_vals,
    blurred_weights,
    out=np.zeros_like(blurred_vals),
    where=blurred_weights > 0
  )

  # start from original image (true background where valid)
  interp_frame = img.copy()

  # only replace masked (signal) regions
  interp_frame[~bgnd_mask] = interp_estimate[~bgnd_mask]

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
'''

def filterSingleFrameClusters(frameNums,cluster_info):
  return
  #Make a dict of unique img_x, img_y and tuple
  #Step through 