from scipy.ndimage import median_filter,gaussian_filter, binary_propagation
from astropy.stats import sigma_clip, mad_std
import numpy as np
import astropy.units as u
import ccdproc as ccdp
from scipy import ndimage
from scipy.spatial.distance import pdist
from skimage import morphology, measure
from sklearn.cluster import DBSCAN
from photutils.background import Background2D
import h5py
from numba import njit
from utils import plotting_utils
import tqdm

class Frame:
  """
  Store cluster information and metadata associated with a single image frame.

  Parameters
  ----------
  frameNum : int
      Frame number in the input HDF5 dataset.
  img_x : float
      Physical x coordinate associated with the image frame.
  img_y : float
      Physical y coordinate associated with the image frame.
  img_z : float
      Physical z coordinate associated with the image frame.
  """
  def __init__(self,frameNum,img_x,img_y,img_z, nRows, nCols, pixel_size_um):
    self.frameNum = frameNum
    self.img_x = img_x
    self.img_y = img_y
    self.img_z = img_z
    self.nRows = nRows
    self.nCols = nCols
    self.pixel_size_um = pixel_size_um

    self.stack_id = -1 #Which image stack this frame belongs to
    self.stack_idx = -1 #Index of this frame in the stack

    self.coords = np.empty((0,2),dtype=int)
    self.labels = np.empty((0,),dtype=int)
    self.intensities = np.empty((0,),dtype=np.float32)

    #self.rejected_coords = np.empty((0,2),dtype=int)
    #self.rejected_labels = np.empty((0,),dtype=int)

    self.baseline_estimate = -1
    self.residual_stdev_estimate = -1
    self.n_hot_pixels = -1

    self.cluster_labels = np.empty((0,),dtype=int)
    self.cluster_integrals = np.empty((0,),dtype=np.float32)
    self.cluster_peaks = np.empty((0,),dtype=np.float32)
    self.cluster_lengths_um = np.empty((0,),dtype=np.float32)
    self.cluster_sizes_um2 = np.empty((0,),dtype=np.float32)

    self.cluster_x_sizes_um = np.empty((0,),dtype=np.float32)
    self.cluster_y_sizes_um = np.empty((0,),dtype=np.float32)

GLOBALS_DICT = None
def init_worker(globals_dict):
  global GLOBALS_DICT
  GLOBALS_DICT = globals_dict

def combine_darks(darks,sigma_thresh=5):
  dark_ccds = [ccdp.CCDData(darks[i], unit=u.adu) for i in range(darks.shape[0])]
  combined_dark_ccd = ccdp.combine(dark_ccds, method='average', sigma_clip=True, 
                                    sigma_clip_low_thresh=sigma_thresh, sigma_clip_high_thresh=sigma_thresh, 
                                    sigma_clip_func=np.ma.median, 
                                    sigma_clip_dev_func=mad_std)
  dark_frame = combined_dark_ccd.data.astype(np.float32)
  del dark_ccds
  return dark_frame

def assign_stacks(frame_info):
  #Group frame numbers by (img_x, img_y)
  xy_groups = {}
  for frame in frame_info.values():
    xy_tuple = (float(frame.img_x),float(frame.img_y))
    if xy_tuple not in xy_groups:
      xy_groups[xy_tuple] = [frame.frameNum]
    else:
      xy_groups[xy_tuple].append(frame.frameNum)

  print(f"Found {len(xy_groups)} unique (x,y) image stacks:")

  stacked_frame_dict = {}
  for stack_id,(xy_tuple,frame_nums) in enumerate(xy_groups.items()):
    #Sort by z, assign stack id and index within stack
    frame_nums.sort(key=lambda frameNum: frame_info[frameNum].img_z)
    
    for stack_idx,frameNum in enumerate(frame_nums):
      frame_info[frameNum].stack_id = stack_id
      frame_info[frameNum].stack_idx = stack_idx
    stacked_frame_dict[stack_id] = frame_nums

    print(f"  Stack {stack_id}: (x,y) = {xy_tuple}, {len(frame_nums)} frames")

  return stacked_frame_dict


def gen_image_stacks(inp_filename, frameNumbers):
  """
  Given an input file and a list of frame numbers, return an image of all of the frames averaged together.

  Parameters
  ----------
  inp_filename : str
      Path to the input HDF5 file.
  frameNumbers : array-like of int
      Frame numbers to include in the averaged image.

  Returns
  -------
  numpy.ndarray
      Averaged image with shape (n_rows, n_cols) and dtype float32.
  """
  with h5py.File(inp_filename, "r") as inpFile:
    data = inpFile["data"]

    framey = data.shape[1]
    framex = data.shape[2]

    stack_img = np.zeros((framey, framex), dtype=np.float32)
    nFrames = len(frameNumbers)
    for frameNum in frameNumbers:
      stack_img += data[frameNum, :, :]

    stack_img /= float(nFrames)
  return stack_img

def clean_hot_pixels_median_spike(img, nSigma=5, threshold=100, offset=0):

  #Apply median filter, subtract from image to calculate residual. Calculate std dev on residual img
  local_med = median_filter(img,size=3)
  residual = img - local_med
  noise = mad_std(residual, ignore_nan=True)

  #Shot noise scales as sqrt(level). Scale the frame's noise to the local level, as in find_clusters
  local_noise = np.sqrt(np.clip(local_med-offset,1,None))
  local_noise *= noise/np.median(local_noise)

  #Find candidate hot pixels from median-filter residual
  candidates_hot_pixels = residual[1:-1,1:-1] > nSigma*local_noise[1:-1,1:-1]
  ys,xs = np.nonzero(candidates_hot_pixels)
  ys += 1
  xs += 1

  #Require candidates to exceed all eight neighbors by threshold
  center = img[ys,xs]
  spike = (
      (center - img[ys-1,xs] > threshold) &
      (center - img[ys+1,xs] > threshold) &
      (center - img[ys,xs-1] > threshold) &
      (center - img[ys,xs+1] > threshold) &
      (center - img[ys-1,xs-1] > threshold) &
      (center - img[ys-1,xs+1] > threshold) &
      (center - img[ys+1,xs-1] > threshold) &
      (center - img[ys+1,xs+1] > threshold)
  )

  #Make a mask of the pixels identified as hot
  hot_mask = np.zeros_like(img,dtype=bool)
  hot_mask[ys[spike],xs[spike]] = True

  #Calculate number of hot pixels for debugging info
  n_hot_pixels = np.count_nonzero(hot_mask)

  #Replace hot pixels with mean of valid surrounding pixels
  for y,x in np.argwhere(hot_mask):
    neighborhood = img[y-1:y+2,x-1:x+2]
    valid_neighbors = ~hot_mask[y-1:y+2,x-1:x+2]
    img[y,x] = np.mean(neighborhood[valid_neighbors])

  return img,n_hot_pixels, hot_mask



def estimate_background_levelset(frame,min_region_size=200,smooth_sigma=15.,find_sigma=1.5,bin_width_nSigma=2.,step_nSigma=5.):
  """
  Estimate the image background as smooth segments separated by sharp steps.

  1. Find background pixels: the image is lightly smoothed (`find_sigma`) and
     binned in intensity, with bins `bin_width_nSigma` noise sigma wide. In each
     bin, connected groups of at least `min_region_size` pixels are background.
     Dots are small groups and are left out. A second set of bins, offset by
     half a bin, catches regions split across a bin edge.
  2. Split the background into segments at sharp steps: pixels where the
     gradient of the lightly smoothed image is above `step_nSigma` times its
     noise are removed, and the rest is labeled into connected segments.
     Segments smaller than `min_region_size` are dropped. Long step lines (the
     edges themselves) use the lightly smoothed image as background.
  3. Average the unsmoothed image within each segment (`smooth_sigma`), using
     only that segment's background pixels, so a step between two segments is
     never smoothed over. Every other pixel (dots) is assigned to the nearest
     segment and filled from that segment's average.

  Only `min_region_size` and `smooth_sigma` are meant to be set per data set.
  The others are in units of the measured noise and should not need changing.

  Parameters
  ----------
  frame : numpy.ndarray
      Input 2D image.
  min_region_size : int, optional
      Minimum number of connected pixels for a region or segment to count as background,
      and minimum length in pixels of a step line. Should be well above the size of a dot.
  smooth_sigma : float, optional
      Gaussian sigma, in pixels, for averaging within each segment.
  find_sigma : float, optional
      Gaussian sigma, in pixels, of the smoothing used only to find regions and steps.
  bin_width_nSigma : float, optional
      Intensity bin width, in units of the noise of the lightly smoothed image.
  step_nSigma : float, optional
      Gradient threshold for a step, in units of the gradient noise.

  Returns
  -------
  numpy.ndarray
      Estimated background image with the same shape as the input frame.
  """
  img = frame.astype(np.float32)

  #Per-pixel noise from differences of horizontal neighbors. Insensitive to smooth backgrounds and sparse dots
  noise = mad_std(np.diff(img,axis=1),ignore_nan=True)/np.sqrt(2)

  #Blank or constant frames (e.g. all-zero frames from stopped runs): nothing to find, return the median
  if not np.isfinite(noise) or noise<=0:
    return np.full(img.shape,np.nanmedian(img),dtype=np.float32)

  #Lightly smoothed image, only used to find background pixels and steps.
  #A 2D Gaussian of sigma s reduces white noise by 1/(2*sqrt(pi)*s)
  smoothed = gaussian_filter(img,sigma=find_sigma)
  smoothed_noise = noise/(2*np.sqrt(np.pi)*find_sigma)
  bin_width = bin_width_nSigma*smoothed_noise

  #############################
  ##1. Find background pixels##
  #############################
  background_mask = np.zeros(img.shape,dtype=bool)
  lowest = np.min(smoothed)
  for offset in [0,0.5*bin_width]:
    bin_index = np.floor((smoothed-lowest+offset)/bin_width).astype(np.int64)
    #Skip bins with too few pixels in the whole image to hold a region
    bin_counts = np.bincount(bin_index.ravel())
    for this_bin in np.flatnonzero(bin_counts>=min_region_size):
      labels,__ = ndimage.label(bin_index==this_bin)
      region_sizes = np.bincount(labels.ravel())
      keep_label = region_sizes>=min_region_size
      keep_label[0] = False #Label 0 is everything outside the bin
      background_mask |= keep_label[labels]

  ######################################
  ##2. Split background at sharp steps##
  ######################################
  #Gradient of the lightly smoothed image, with its noise measured on background pixels
  grad_y,grad_x = np.gradient(smoothed)
  if np.any(background_mask):
    grad_noise = mad_std(np.concatenate((grad_x[background_mask],grad_y[background_mask])))
  else:
    grad_noise = mad_std(np.concatenate((grad_x.ravel(),grad_y.ravel())))
  step_mask = np.hypot(grad_x,grad_y) > step_nSigma*grad_noise

  #Long step lines (the edges themselves) keep the lightly smoothed image as background, so the transition between
  #segments is modeled. A line must span at least min_region_size pixels in x or y, which leaves out the rims of dots
  #and aggregates (rings no wider than the object)
  step_labels,nSteps = ndimage.label(step_mask)
  keep_step = np.zeros(nSteps+1,dtype=bool)
  for step,box in enumerate(ndimage.find_objects(step_labels),start=1):
    keep_step[step] = max(box[0].stop-box[0].start,box[1].stop-box[1].start) >= min_region_size
  edge_lines = keep_step[step_labels]
  #Widen the lines by a few pixels to cover the tails of the transition, which fall just below the gradient threshold
  edge_lines = ndimage.binary_dilation(edge_lines,iterations=int(np.ceil(2*find_sigma)))

  #Connected segments of background, keeping only large ones. Labels renumbered 1..nSegments
  segment_labels,__ = ndimage.label(background_mask & ~step_mask)
  segment_sizes = np.bincount(segment_labels.ravel())
  keep_segment = segment_sizes>=min_region_size
  keep_segment[0] = False
  new_label = np.zeros(len(segment_sizes),dtype=np.int64)
  new_label[keep_segment] = np.arange(1,np.count_nonzero(keep_segment)+1)
  segment_labels = new_label[segment_labels]
  nSegments = np.count_nonzero(keep_segment)

  #No background found: return the median
  if nSegments==0:
    return np.full(img.shape,np.nanmedian(img),dtype=np.float32)

  #Every pixel belongs to its nearest segment. Segment pixels belong to their own
  __,nearest = ndimage.distance_transform_edt(segment_labels==0,return_indices=True)
  pixel_segment = segment_labels[nearest[0],nearest[1]]

  ##################################
  ##3. Average within each segment##
  ##################################
  bgnd = np.zeros(img.shape,dtype=np.float32)
  pad = int(np.ceil(4*smooth_sigma)) #Gaussian truncated at 4 sigma
  for segment,box in enumerate(ndimage.find_objects(pixel_segment),start=1):
    if box is None:
      continue
    #Bounding box of the pixels this segment fills, padded so the average can use segment pixels just outside it
    y0 = max(box[0].start-pad,0)
    y1 = min(box[0].stop+pad,img.shape[0])
    x0 = max(box[1].start-pad,0)
    x1 = min(box[1].stop+pad,img.shape[1])

    #Normalized convolution: average of this segment's own background pixels only
    weights = (segment_labels[y0:y1,x0:x1]==segment).astype(np.float32)
    blurred_vals = gaussian_filter(img[y0:y1,x0:x1]*weights,sigma=smooth_sigma,truncate=4)
    blurred_weights = gaussian_filter(weights,sigma=smooth_sigma,truncate=4)
    segment_average = np.divide(blurred_vals,blurred_weights,out=np.zeros_like(blurred_vals),where=blurred_weights>1e-6)

    #Pixels filled by this segment. Holes wider than the kernel have no weight: use the nearest pixel that has one
    fill = pixel_segment[y0:y1,x0:x1]==segment
    no_weight = blurred_weights<=1e-6
    if np.any(fill & no_weight):
      __,nearest_weighted = ndimage.distance_transform_edt(no_weight,return_indices=True)
      segment_average = segment_average[nearest_weighted[0],nearest_weighted[1]]
    bgnd[y0:y1,x0:x1][fill] = segment_average[fill]

  #Edge lines: lightly smoothed image
  bgnd[edge_lines] = smoothed[edge_lines]

  return bgnd

def estimate_background_median(frame,median_filter_kernel=31,gaussian_filter_sigma=30,downsample=1):
  """
  Estimate the image background using median followed by Gaussian filtering.

  Parameters
  ----------
  frame : numpy.ndarray
      Input 2D image.
  median_filter_kernel : int, optional
      Kernel size used for the median filter.
  gaussian_filter_sigma : float, optional
      Standard deviation of the Gaussian filter applied after median
      filtering.
  downsample : int, optional
      Factor by which the image is downsampled before background estimation.
      A value of 1 disables downsampling.

  Returns
  -------
  numpy.ndarray
      Estimated background image with the same shape as the input frame.
  """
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

@njit(cache=True)
def estimate_background_CMA_1D(frame,halfwidth=30,reject_threshold=4):
  bgnd = np.zeros(frame.shape,dtype=np.float32)
  nSamples = 2*halfwidth

  for row in range(frame.shape[0]):
    #Preload samples
    initial_samples = frame[row,0:nSamples]
    median = np.median(initial_samples)
    sigma = np.std(initial_samples)

    valid = np.abs(initial_samples-median) < reject_threshold*sigma
    samples = np.where(valid,initial_samples,median).astype(np.float32)

    #Calculate starting parameters
    mean = np.mean(samples)
    median = np.median(samples)
    sigma = np.std(samples)

    #Running sums of the samples and their squares, for updating the mean and std without re-summing the window. float64 to limit rounding
    sample_sum = 0.0
    sample_sq_sum = 0.0
    for sample in samples:
      sample_sum += np.float64(sample)
      sample_sq_sum += (np.float64(sample)*np.float64(sample))

    #The samples kept in sorted order, so the median is just the middle of the array
    sorted_samples = np.sort(samples)
    
    #samples is a circular buffer: the oldest sample is at oldest_idx, and the new pixel overwrites it
    oldest_idx = 0

    #Step through row pixels
    for col in range(frame.shape[1]):
      if abs(frame[row,col]-median) < reject_threshold*sigma:
        #Update the running sums: add the new pixel, remove the oldest sample
        new_value = np.float64(frame[row,col])
        oldest_value = np.float64(samples[oldest_idx])
        sample_sum += (new_value-oldest_value)
        sample_sq_sum += (new_value*new_value-oldest_value*oldest_value)

        #Update the sorted samples: remove the oldest sample by shifting everything above it down one place,
        #then insert the new pixel at its sorted position by shifting everything above it up one place
        remove_idx = np.searchsorted(sorted_samples,samples[oldest_idx])
        for k in range(remove_idx,nSamples-1):
          sorted_samples[k] = sorted_samples[k+1]
        insert_idx = np.searchsorted(sorted_samples[:nSamples-1],frame[row,col])
        for k in range(nSamples-1,insert_idx,-1):
          sorted_samples[k] = sorted_samples[k-1]
        sorted_samples[insert_idx] = frame[row,col]

        #Overwrite the oldest sample with the new pixel. The next oldest is one place along
        samples[oldest_idx] = frame[row,col]
        oldest_idx = (oldest_idx+1)%nSamples

        #Update moving sample parameters
        #nSamples is even, so the median is the mean of the two middle samples
        median = 0.5*(np.float64(sorted_samples[nSamples//2-1])+np.float64(sorted_samples[nSamples//2]))
        mean = sample_sum/nSamples
        sigma = np.sqrt(max(sample_sq_sum/nSamples-mean*mean,0.0))

      bgnd[row,col] = mean

  return bgnd

def estimate_background_CMA(frame,halfwidth=30,reject_threshold=4):
  #Left to right
  bgnd_lr = estimate_background_CMA_1D(frame,halfwidth,reject_threshold)

  #Right to left
  bgnd_rl = np.fliplr(estimate_background_CMA_1D(np.fliplr(frame),halfwidth,reject_threshold))

  #Top to bottom
  bgnd_tb = estimate_background_CMA_1D(frame.T,halfwidth,reject_threshold).T

  #Bottom to top
  bgnd_bt = np.fliplr(estimate_background_CMA_1D(np.fliplr(frame.T),halfwidth,reject_threshold)).T

  bgnd = 0.25*(bgnd_lr+bgnd_rl+bgnd_tb+bgnd_bt)
  #bgnd = np.median(np.stack([bgnd_lr,bgnd_rl,bgnd_tb,bgnd_bt]),axis=0)

  return bgnd

def compute_threshold_mask(subtracted_frame,low,high,min_seed_size=1):
  #Equivalent to a hysteresis threshold but with additional requirements on seed size
  low_mask = subtracted_frame > low
  high_mask = subtracted_frame > high

  if min_seed_size > 1:
    high_mask = morphology.remove_small_objects(high_mask,max_size=min_seed_size - 1,connectivity=2)

  threshold_mask = binary_propagation(high_mask,structure=np.ones((3,3),dtype=bool),mask=low_mask)

  #Return threshold mask
  return threshold_mask.astype(np.bool_)

def get_clustered_connected_pixels(threshold_mask):
  #Label touching signal regions as separate clusters
  labeled_mask,__ = ndimage.label(threshold_mask,structure=np.ones((3,3),dtype=bool))

  coords = np.column_stack(np.nonzero(labeled_mask))

  if len(coords)==0:
    return np.empty((0,2),dtype=int),np.empty((0,),dtype=int)

  #zero-index the labels
  labels = labeled_mask[coords[:,0],coords[:,1]] - 1

  return coords,labels

def interpolate_backgrounds_gaussian(img,bgnd_mask,sigma=40):
  smoothed_frame = img.copy()
  smoothed_frame[~bgnd_mask] = 0

  blurred_vals = ndimage.gaussian_filter(smoothed_frame,sigma=sigma,truncate=6)
  blurred_weights = ndimage.gaussian_filter(bgnd_mask.astype(np.float32),sigma=sigma,truncate=6)

  interp_estimate = np.divide(blurred_vals,blurred_weights,out=np.zeros_like(blurred_vals),where=blurred_weights>0)

  #Masked regions much larger than sigma have no nearby background to interpolate from.
  #Use a very coarse median-filtered background there, with masked pixels set to the median background so signal can't bias it
  poorly_constrained = blurred_weights < 1e-3
  if np.any(poorly_constrained):
    filled = np.where(bgnd_mask,img,np.median(img[bgnd_mask]))
    coarse_bgnd = estimate_background_median(filled,median_filter_kernel=33,gaussian_filter_sigma=2,downsample=16)
    interp_estimate[poorly_constrained] = coarse_bgnd[poorly_constrained]

  return interp_estimate


def filter_single_frame_clusters(cluster_info,frame_stack_dict,nRows,nCols):
  print("Filtering clusters that don't appear in a neighboring frame to reduce noise")
  #Track how many clusters are removed
  nRemoved=0

  for stack in frame_stack_dict.values():

    #Warn if neighbor clusters are far apart, with "far" being 20um
    for i in range(len(stack)-1):
      dz = abs(cluster_info[stack[i+1]].img_z-cluster_info[stack[i]].img_z)
      if dz>20:
        print(f"WARNING: Frames {stack[i]} and {stack[i+1]} are separated by {dz:.1f} um; neighboring-slice filtering may be unreliable")

    #Can't really filter if there's just one frame in the stack
    if len(stack)==1:
      continue

    #Step through frameNum
    for iframe,frameNum in enumerate(stack):
      #Make blank images to store clusters in current/next frame
      prevFrame = np.zeros((nRows,nCols),dtype=bool)
      currentFrame = np.zeros((nRows,nCols),dtype=bool)
      nextFrame = np.zeros((nRows,nCols),dtype=bool)

      #Populate the previous/current/next frame images
      if iframe>0:
        prevCoords = cluster_info[stack[iframe-1]].coords
        prevFrame[prevCoords[:,0],prevCoords[:,1]] = True
      currentCoords = cluster_info[stack[iframe]].coords
      currentFrame[currentCoords[:,0],currentCoords[:,1]] = True
      if iframe<len(stack)-1:
        nextCoords = cluster_info[stack[iframe+1]].coords
        nextFrame[nextCoords[:,0],nextCoords[:,1]] = True

      #Find fixels that show up in current frame and either of neighboring frames
      overlapFrame = currentFrame & (prevFrame | nextFrame)

      #Get the coords and labels in the current frame
      coords = cluster_info[frameNum].coords
      labels = cluster_info[frameNum].labels

      #Which pixels of this frame overlap a neighboring frame
      pixel_overlaps = overlapFrame[coords[:,0],coords[:,1]]

      #Keep every pixel of any cluster with at least one overlapping pixel
      overlapping_labels = np.unique(labels[pixel_overlaps])
      keep_mask = np.isin(labels,overlapping_labels)
      nRemoved += len(np.unique(labels))-len(overlapping_labels)

      #Remove labels and coords for clusters with no neighboring-frame overlap
      cluster_info[frameNum].coords = coords[keep_mask]
      cluster_info[frameNum].labels = labels[keep_mask]

  print(f"Removed {nRemoved} clusters without events in neighboring frames")
  return cluster_info


def bridge_clusters(frame):
  CONFIG = GLOBALS_DICT["CONFIG"]

  #Nothing to bridge in an empty frame
  if len(frame.coords)==0:
    return {"frameNum":frame.frameNum,"coords":frame.coords,"labels":frame.labels}

  #Growing clusters by half the bridge distance makes clusters within the bridge distance touch
  grow_radius = CONFIG["bridge_max_distance_px"]/2.

  #Draw this frame's cluster pixels into a mask
  cluster_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
  cluster_mask[frame.coords[:,0],frame.coords[:,1]] = True

  #Dilate the signal by half the bridge distance. Clusters closer than the bridge distance now touch
  #distance_transform_edt calculates the distance of each pixel to the nearest 0 in the array, so
  #this returns a map of all pixels within grow_radius of a signal pixel
  grown_mask = ndimage.distance_transform_edt(~cluster_mask) <= grow_radius

  #Now we re-label the connected components using the grown_mask
  region_map,__ = ndimage.label(grown_mask,structure=np.ones((3,3),dtype=bool))

  #Go back and assign (undilated) signal pixels based on our new labels.
  signal_regions = region_map*cluster_mask

  #One convex hull per region, around all its signal pixels together. This fills the gap between clusters in the same region
  hull_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
  #One entry per cluster label in signal_regions (background 0 is skipped automatically)
  for cluster in measure.regionprops(signal_regions):
    #cluster.slice is the box around the cluster, cluster.image_convex is its hull inside that box
    hull_mask[cluster.slice] = hull_mask[cluster.slice] | cluster.image_convex

  #Dilate after the neighbor filter and hulls, so the filter sees undilated clusters
  #A square max filter equals a square binary dilation, but runs as two 1D passes
  if CONFIG["threshold_mask_dilate_size"]>0:
    hull_mask = ndimage.maximum_filter(hull_mask,size=2*CONFIG["threshold_mask_dilate_size"]+1,mode="constant",cval=0)

  #Relabel. Overlapping or touching hulls become one cluster
  coords,labels = get_clustered_connected_pixels(hull_mask)

  #Relabel. Overlapping or touching hulls become one cluster
  coords,labels = get_clustered_connected_pixels(hull_mask)

  return {"frameNum":frame.frameNum,"coords":coords,"labels":labels}

def dilate_clusters_in_z(frame_info,frame_stack_dict,z_dilation_setting,z_dilation_distance_um):
  print("Dilating clusters in z")
  eps = 1e-6 #to deal with float precision when grouping frames by deltaZ

  #Save original coords so pixels added to one frame don't spread to further frames
  original_coords = {}
  for frameNum,frame in frame_info.items():
    original_coords[frameNum] = frame.coords.copy()

  #Loop over stacks
  for stack in frame_stack_dict.values():
    print("On next stack")
    #z of each frame in this stack, sorted since the stack is sorted
    stack_zs = np.array([frame_info[frameNum].img_z for frameNum in stack])

    #Loop over frames in the stack
    for iframe,frameNum in enumerate(tqdm.tqdm(stack)):
      frame = frame_info[frameNum]

      #Find the frames in this frame's dilation window, including this frame. The stack is sorted by z, so the window is a slice of it
      if z_dilation_setting=="neighbor":
        dilation_frameNums = stack[max(0,iframe-1):iframe+2]
      else:
        #First and one-past-last frames within the dilation distance. Small tolerance for float rounding
        start = np.searchsorted(stack_zs,stack_zs[iframe]-z_dilation_distance_um-eps,side="left")
        end = np.searchsorted(stack_zs,stack_zs[iframe]+z_dilation_distance_um+eps,side="right")
        dilation_frameNums = stack[start:end]

      #Project the original pixels of every frame in the dilation window, including this one
      combined_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
      for dilationFrameNum in dilation_frameNums:
        dilation_coords = original_coords[dilationFrameNum]
        combined_mask[dilation_coords[:,0],dilation_coords[:,1]] = True

      #Cluster the projected pixels. Clusters connected through pixels from the window merge into one
      frame.coords,frame.labels = get_clustered_connected_pixels(combined_mask)

  return frame_info

#######################################################################################################
def find_clusters(img):
  img = img.astype(np.float32)
  #Set-up
  CONFIG = GLOBALS_DICT["CONFIG"]

  #Holds images at various states of processing. Only filled if PLOT_CLUSTERS is set.
  plot_images = {"raw":None,"dark_and_hot_pix_corrected":None,"hot_pixels":None,"bgnd_estimate":None,"bgnd_subtracted":None,"blurred":None,"threshold_mask":None,"coords":None,"labels":None}

  #Store the raw image
  if GLOBALS_DICT["PLOT_CLUSTERS"]:
    plot_images["raw"] = img.copy()

  ##################################
  ##2. Subtract dark, if requested##
  ##################################
  if GLOBALS_DICT["DARK_FRAME"] is not None:
    img -= GLOBALS_DICT["DARK_FRAME"] 

  ###########################
  ##3. Deal with hot pixels##
  ###########################
  offset = 0 if GLOBALS_DICT["DARK_FRAME"] is not None else CONFIG["camera_offset_adc"]
  img,n_hot_pixels,hot_mask = clean_hot_pixels_median_spike(img,nSigma=CONFIG["hotPixels_nSigma"],threshold=CONFIG["hotPixels_threshold"],offset=offset)

  #Store the hox pixel corrected and dark-corrected image
  if GLOBALS_DICT["PLOT_CLUSTERS"]: 
    plot_images["dark_and_hot_pix_corrected"] = img.copy()
    plot_images["hot_pixels"] = hot_mask
    

  ##########################
  ##4. Estimate background##
  ##########################
  #Two approaches being tested: Median filter, and 2D CMA filter
  #Median - more of a standard algorithm
  if CONFIG["bgnd_estimate_type"]=="median":
    bgnd = estimate_background_median(img,median_filter_kernel=CONFIG["median_kernel_size"],gaussian_filter_sigma=CONFIG["median_blur_sigma"],downsample=CONFIG["median_downsample"])
  #CMA - seems to be working better, quicker.
  elif CONFIG["bgnd_estimate_type"]=="cma":
    bgnd = estimate_background_CMA(img,halfwidth=CONFIG["cma_halfwidth"],reject_threshold=CONFIG["cma_reject_threshold"])
    #We apply this outside our bgnd estimae so we can accelerate the CMA filtering using numba
    bgnd = gaussian_filter(bgnd, sigma=CONFIG["cma_blur_sigma"])
    
  #Level set - smooth segments separated by sharp steps. Keeps sharp steps in the background
  elif CONFIG["bgnd_estimate_type"]=="levelset":
    bgnd = estimate_background_levelset(img,min_region_size=CONFIG["levelset_min_region_size"],smooth_sigma=CONFIG["levelset_smooth_sigma"])

  #Subtract the bgnd
  img -= bgnd

  #Estimate background level, standard deviation
  baseline_estimate = np.nanmedian(bgnd)
  residual_stdev_estimate = mad_std(img, ignore_nan=True)

  #Store the background estimate, if plotting
  if GLOBALS_DICT["PLOT_CLUSTERS"]:
    plot_images["bgnd_estimate"] = bgnd
    plot_images["bgnd_subtracted"] = img.copy()

  #If we are only calculating baseline/dev, we can return
  if GLOBALS_DICT["METADATA_ONLY"]:
    return {"coords":np.empty((0,2), dtype=int),"labels":np.empty((0,), dtype=int),"baseline_estimate":baseline_estimate,"residual_stdev_estimate":residual_stdev_estimate,"n_hot_pixels":n_hot_pixels,}

  #Normalize residual by local noise so thresholds are in local sigma. Shot noise scales as sqrt(bgnd)
  bgnd_level = bgnd if GLOBALS_DICT["DARK_FRAME"] is not None else bgnd - CONFIG["camera_offset_adc"]
  noise_map = np.sqrt(np.clip(bgnd_level,1,None))
  noise_map *= residual_stdev_estimate/np.median(noise_map)
  img /= noise_map
  
  ######################################
  ##5. Threshold to find signal pixels##
  ######################################
  #Apply gaussian blur before thresholding to average out noise
  img = ndimage.gaussian_filter(img, sigma=CONFIG["hysteresis_pre_blur_sigma"])
  
  #Compute hysteresis threshold mask
  blurred_noise = mad_std(img, ignore_nan=True) #Different from residual_stdev_estimate since we did a gaussian blur first
  threshold_mask = compute_threshold_mask(img,CONFIG["hysteresis_low_sigma"]*blurred_noise,CONFIG["hysteresis_high_sigma"]*blurred_noise,CONFIG["hysteresis_min_seed_size"])

  #Store blurred and threshold mask if plotting
  if GLOBALS_DICT["PLOT_CLUSTERS"]:
    plot_images["blurred"] = img.copy()
    plot_images["threshold_mask"] = threshold_mask

  ################
  ##6 clustering##
  ################
  #Cluster to join non-contiguous pixels into clusters
  coords,labels = get_clustered_connected_pixels(threshold_mask)

  if GLOBALS_DICT["PLOT_CLUSTERS"]:
    plot_images["coords"] = coords
    plot_images["labels"] = labels
    plotting_utils.show_cluster_plots(plot_images)

  ##########
  ##Return##
  ##########
  return {"coords":coords,"labels":labels,"baseline_estimate":baseline_estimate,"residual_stdev_estimate":residual_stdev_estimate,"n_hot_pixels":n_hot_pixels}



#####################################################################################
def integrate_clusters(frame):

  #Set-up
  CONFIG = GLOBALS_DICT["CONFIG"]
  frameNum = frame.frameNum
  coords = frame.coords
  labels = frame.labels

  ######################
  ##1. Get light frame##
  ######################
  with h5py.File(GLOBALS_DICT["INPUT_FILENAME"],"r") as inpFile:
    img = inpFile["data"][frameNum].astype(np.float32)

  #Holds images at various states of processing
  plot_images = {"frameNum":frameNum,
                 "raw":None,"dark_and_hot_pix_corrected":None,
                 "masked":None,"bgnd":None,"bgnd_subtracted":None,
                 "coords":None,"labels":None}

  if GLOBALS_DICT["PLOT_INTEGRALS"]:
    plot_images["raw"] = img.copy()

  ##################################
  ##2. Subtract dark, if requested##
  ##################################
  if GLOBALS_DICT["DARK_FRAME"] is not None:
    img -= GLOBALS_DICT["DARK_FRAME"]

  ###########################
  ##3. Deal with hot pixels##
  ###########################
  offset = 0 if GLOBALS_DICT["DARK_FRAME"] is not None else CONFIG["camera_offset_adc"]
  img,n_hot_pixels,__ = clean_hot_pixels_median_spike(img,nSigma=CONFIG["hotPixels_nSigma"],threshold=CONFIG["hotPixels_threshold"],offset=offset)

  if GLOBALS_DICT["PLOT_INTEGRALS"]:
    plot_images["dark_and_hot_pix_corrected"] = img.copy()

  ##########################
  ##4. Mask signal regions##
  ##########################
  background_mask = np.ones(img.shape,dtype=bool)

  if len(coords)>0:
    background_mask[coords[:,0],coords[:,1]] = False

  #Dilate the masked signal regions, so faint signal just outside the stored pixels is not used in the background estimate
  if CONFIG["bgnd_mask_dilate_size"]>0:
    signal_mask = ~background_mask
    signal_mask = ndimage.binary_dilation(signal_mask,structure=np.ones((2*CONFIG["bgnd_mask_dilate_size"]+1,2*CONFIG["bgnd_mask_dilate_size"]+1),dtype=bool))
    background_mask = ~signal_mask


  if GLOBALS_DICT["PLOT_INTEGRALS"]:
    plot_images["masked"] = background_mask

  baseline_estimate = np.nanmedian(img[background_mask])

  ####################################
  ##5. Interpolate bgnd under pixels##
  ####################################
  interp_bgnd_frame = interpolate_backgrounds_gaussian(img,background_mask,sigma=CONFIG["bgnd_interpolation_sigma"])

  if GLOBALS_DICT["PLOT_INTEGRALS"]:
    plot_images["bgnd"] = interp_bgnd_frame

  #####################
  ##6. Subtract bgnd##
  #####################
  img -= interp_bgnd_frame

  if GLOBALS_DICT["PLOT_INTEGRALS"]:
    plot_images["bgnd_subtracted"] = img.copy()

  residual_stdev_estimate = mad_std(img[background_mask],ignore_nan=True)

  #################
  ##7. Integrate##
  #################
  intensities = img[coords[:,0],coords[:,1]]

  if GLOBALS_DICT["PLOT_INTEGRALS"]:
    plot_images["coords"] = coords
    plot_images["labels"] = labels
    plotting_utils.show_integral_plots(plot_images)

  ##########
  ##Return##
  ##########
  return {"frameNum":frameNum,"intensities":intensities,
          "baseline_estimate":baseline_estimate,"residual_stdev_estimate":residual_stdev_estimate,"n_hot_pixels":n_hot_pixels}

def close_clusters_in_z(frame_info,frame_stack_dict,z_closing_distance_um):
  #Fill gaps in z: a pixel is added to a frame if it's clustered in some frame within z_closing_distance_um before it
  #and in some frame within z_closing_distance_um after it. Bridges clusters that drop out for a few frames (e.g. blinking dots)
  #without extending them past their first and last detected frames
  print("Closing clusters in z")
  eps = 1e-6 #to deal with float precision when grouping frames by deltaZ

  #Save original coords so pixels added to one frame don't spread to further frames
  original_coords = {}
  for frameNum,frame in frame_info.items():
    original_coords[frameNum] = frame.coords.copy()

  #Loop over stacks
  for stack in frame_stack_dict.values():
    print("On next stack")
    #z of each frame in this stack, sorted since the stack is sorted
    stack_zs = np.array([frame_info[frameNum].img_z for frameNum in stack])

    #Loop over frames in the stack
    for iframe,frameNum in enumerate(tqdm.tqdm(stack)):
      frame = frame_info[frameNum]

      #First and one-past-last frames within the closing distance. Small tolerance for float rounding
      start = np.searchsorted(stack_zs,stack_zs[iframe]-z_closing_distance_um-eps,side="left")
      end = np.searchsorted(stack_zs,stack_zs[iframe]+z_closing_distance_um+eps,side="right")

      #Pixels clustered in this frame or a frame before it within the distance, and in this frame or a frame after it
      before_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
      for closingFrameNum in stack[start:iframe+1]:
        closing_coords = original_coords[closingFrameNum]
        before_mask[closing_coords[:,0],closing_coords[:,1]] = True
      after_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
      for closingFrameNum in stack[iframe:end]:
        closing_coords = original_coords[closingFrameNum]
        after_mask[closing_coords[:,0],closing_coords[:,1]] = True

      #Cluster the closed pixels. This frame's own pixels are in both masks, so they're always kept
      frame.coords,frame.labels = get_clustered_connected_pixels(before_mask&after_mask)

  return frame_info