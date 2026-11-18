from scipy.ndimage import median_filter,gaussian_filter, binary_propagation
from astropy.stats import sigma_clip, mad_std
import numpy as np
import astropy.units as u
import ccdproc as ccdp
from scipy import ndimage
from scipy.spatial.distance import pdist
from skimage import morphology
from sklearn.cluster import DBSCAN
from photutils.background import Background2D
import h5py
from numba import njit
from utils import plotting_utils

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
  """
  Initialize global processing parameters for each of the core we run our analysis pipeline on.

  Parameters
  ----------
  globals_dict : dict
      Dictionary containing configuration parameters, dark frame, and
      processing flags.

  Returns
  -------
  None
  """
  global GLOBALS_DICT
  GLOBALS_DICT = globals_dict

def combine_darks(darks,sigma_thresh=5):
  """
  Combine multiple dark frames into a single averaged dark image.

  The input frames are sigma clipped before averaging to suppress outliers.

  Parameters
  ----------
  darks : array-like
      Numpy array of dark images with shape (n_frames, n_rows, n_cols).
  sigma_thresh : float, optional
      Sigma threshold used for clipping outlier values of a pixel between different dark frames.

  Returns
  -------
  numpy.ndarray
      Combined dark image with shape (n_rows, n_cols) and dtype float32.
  """
  dark_ccds = [ccdp.CCDData(darks[i], unit=u.adu) for i in range(darks.shape[0])]
  combined_dark_ccd = ccdp.combine(dark_ccds, method='average', sigma_clip=True, 
                                    sigma_clip_low_thresh=sigma_thresh, sigma_clip_high_thresh=sigma_thresh, 
                                    sigma_clip_func=np.ma.median, 
                                    sigma_clip_dev_func=mad_std)
  dark_frame = combined_dark_ccd.data.astype(np.float32)
  del dark_ccds
  return dark_frame

def get_unique_stack_frame_nums(frame_info):
  """
  Return all frames corresponding to the same img_x and img_y positions, i.e. what we need to form a stack

  Parameters
  ----------
  frame_info : dict
      Dictionary of Frame objects indexed by frame number.

  Returns
  -------
  dict
      Dictionary indexed by (img_x, img_y), with each value containing the
      frame numbers belonging to that image stack.
  """
  stacked_frame_dict = {}
  for frame in frame_info.values():
    xy_tuple = (float(frame.img_x),float(frame.img_y))
    if not xy_tuple in stacked_frame_dict:
      stacked_frame_dict[xy_tuple] = [frame.frameNum]
    else:
      stacked_frame_dict[xy_tuple].append(frame.frameNum)
      
  print(f"Found {len(stacked_frame_dict)} unique (x,y) image stacks. Stack coords are:")
  for xy_tuple in stacked_frame_dict.keys():
    print(xy_tuple)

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

def clean_hot_pixels_median_spike(img, nSigma=5, threshold=100):
  """
  Identify and replace isolated hot pixels in an image.

  A 3x3 median-filtered image is first subtracted from the input image, and
  the noise level is estimated from the MAD standard deviation of these
  residuals. A pixel is identified as hot if its residual exceeds `nSigma`
  times this noise estimate and its intensity exceeds each of its eight
  immediate neighbors by more than `threshold`. Edge pixels of the image
  are not tested.

  Each identified hot pixel is replaced by the mean of its neighboring
  pixels, excluding any neighbors that were also identified as hot.

  Parameters
  ----------
  img : numpy.ndarray
      Input 2D image.
  nSigma : float, optional
      Minimum residual significance required to identify a hot pixel.
  threshold : float, optional
      Minimum intensity above each neighboring pixel required to identify
      a hot pixel.

  Returns
  -------
  numpy.ndarray
      Image with hot pixels cleaned and replaced.
  int
      Number of identified hot pixels.
  """
  
  #Apply median filter, subtract from image to calculate residual. Calculate std dev on residual img
  local_med = median_filter(img,size=3)
  residual = img - local_med
  noise = mad_std(residual, ignore_nan=True)

  #Find candidate hot pixels from median-filter residual
  candidates_hot_pixels = residual[1:-1,1:-1] > nSigma*noise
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

  return img,n_hot_pixels 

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
  """
  Estimate the image background along rows using a conditional moving average.

  Each row is scanned from left to right. A fixed-length sample buffer is
  initialized from the first `2*halfwidth` pixels. Pixels that deviate from
  the current local median by more than `reject_threshold` standard deviations
  are excluded from the moving sample window.

  Parameters
  ----------
  frame : numpy.ndarray
      Input 2D image.
  halfwidth : int, optional
      Half-width of the moving sample window.
  reject_threshold : float, optional
      Number of standard deviations used to reject pixels from the moving
      background sample.

  Returns
  -------
  numpy.ndarray
      Row-wise background estimate with the same shape as the input frame.
  """
  bgnd = np.zeros(frame.shape,dtype=np.float32)

  for row in range(frame.shape[0]):
    #Preload samples
    initial_samples = frame[row,0:2*halfwidth]
    median = np.median(initial_samples)
    sigma = np.std(initial_samples)

    valid = np.abs(initial_samples-median) < reject_threshold*sigma
    samples = np.where(valid,initial_samples,median).astype(np.float32)

    #Calculate starting parameters
    mean = np.mean(samples)
    median = np.median(samples)
    sigma = np.std(samples)

    #Step through row pixels
    for col in range(frame.shape[1]):
      if abs(frame[row,col]-median) < reject_threshold*sigma:
        samples[:-1] = samples[1:] #Shift
        samples[-1] = frame[row,col] #Replace last element

        #Update moving sample parameters
        median = np.median(samples)
        sigma = np.std(samples)
        mean = np.mean(samples)

      bgnd[row,col] = mean

  return bgnd

def estimate_background_CMA(frame,halfwidth=30,reject_threshold=4):
  """
  Estimate the 2D image background using a conditional moving average.

  Conditional moving-average estimates are calculated in four directions:
  left-to-right, right-to-left, top-to-bottom, and bottom-to-top. The four
  directional background estimates are averaged to reduce directional bias
  in the moving-average calculation.

  Parameters
  ----------
  frame : numpy.ndarray
      Input 2D image.
  halfwidth : int, optional
      Half-width of the moving sample window.
  reject_threshold : float, optional
      Number of standard deviations used to reject pixels from the moving
      background sample.

  Returns
  -------
  numpy.ndarray
      Estimated background image with the same shape as the input frame.
  """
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
  """
  Compute a hysteresis threshold mask for a background-subtracted image.

  Pixels above the high threshold form signal seeds. Connected pixels above
  the low threshold are retained when connected to a valid seed.

  Parameters
  ----------
  subtracted_frame : numpy.ndarray
      Background-subtracted 2D image.
  low : float
      Lower hysteresis threshold.
  high : float
      Upper hysteresis threshold used to define signal seeds.
  min_seed_size : int, optional
      Minimum number of connected pixels required for a high-threshold seed.

  Returns
  -------
  numpy.ndarray
      Boolean mask identifying thresholded signal pixels.
  """
  #Equivalent to a hysteresis threshold but with additional requirements on seed size
  low_mask = subtracted_frame > low
  high_mask = subtracted_frame > high

  if min_seed_size > 1:
    high_mask = morphology.remove_small_objects(high_mask,max_size=min_seed_size - 1,connectivity=2)

  threshold_mask = binary_propagation(high_mask,structure=np.ones((3,3),dtype=bool),mask=low_mask)

  #Return threshold mask
  return threshold_mask.astype(np.bool_)

def get_clustered_connected_pixels(threshold_mask):
  """
  Identify connected clusters in a threshold mask.

  Above-threshold pixels connected through horizontal, vertical, or 
  diagonal are assigned to the same cluster.

  Parameters
  ----------
  threshold_mask : numpy.ndarray
      Boolean 2D mask containing candidate signal pixels.

  Returns
  -------
  numpy.ndarray
      Integer array with shape (n_pixels, 2) containing pixel coordinates
      as (row, column).
  numpy.ndarray
      Integer array with shape (n_pixels,) containing the cluster label
      associated with each coordinate.
  """
  #Label touching signal regions as separate clusters
  labeled_mask,__ = ndimage.label(threshold_mask,structure=np.ones((3,3),dtype=bool))

  coords = np.column_stack(np.nonzero(labeled_mask))

  if len(coords)==0:
    return np.empty((0,2),dtype=int),np.empty((0,),dtype=int)

  #zero-index the labels
  labels = labeled_mask[coords[:,0],coords[:,1]] - 1

  return coords,labels

def interpolate_backgrounds_gaussian(img,bgnd_mask,sigma=40):
  """
  Estimate the image background using masked Gaussian interpolation.

  We apply a gaussian filter to the background pixels. This spreads some of their
  intensities into masked regions. We reweight those intensities by a gaussian blur
  to the mask itself, yielding the expected intensity fraction in the hole. We re-
  weight to get the actual background in the hole.

  Parameters
  ----------
  img : numpy.ndarray
      Input 2D image.
  bgnd_mask : numpy.ndarray
      Boolean mask where True identifies pixels available for background
      estimation and False identifies masked signal pixels.
  sigma : float, optional
      Gaussian smoothing sigma used for interpolation.

  Returns
  -------
  numpy.ndarray
      Interpolated background estimate over the full image.
  """
  smoothed_frame = img.copy()
  smoothed_frame[~bgnd_mask] = 0

  blurred_vals = ndimage.gaussian_filter(smoothed_frame,sigma=sigma,truncate=6)
  blurred_weights = ndimage.gaussian_filter(bgnd_mask.astype(np.float32),sigma=sigma,truncate=6)

  if np.any(~bgnd_mask):
    min_weight = np.min(blurred_weights[~bgnd_mask])
    if min_weight < 1e-3:
      print(f"WARNING: Poorly constrained background interpolation in large masked region, can try to increase 'bgnd_interpolation_sigma' up from {sigma}")
      
  interp_estimate = np.divide(blurred_vals,blurred_weights,out=np.zeros_like(blurred_vals),where=blurred_weights>0)

  return interp_estimate

def filter_single_frame_clusters(cluster_info,nRows,nCols):
  """
  Remove 2D clusters that do not overlap signal in an adjacent z slice.

  Frames are grouped by their image x and y coordinates and sorted by z
  position. For each cluster in a frame, the entire cluster is retained if
  at least one of its pixels overlaps a selected pixel in either the
  preceding or following frame in the stack. Clusters with no neighboring
  slice overlap are removed. If only one slice is analyzed, keeps all.

  Parameters
  ----------
  cluster_info : dict
      Dictionary of Frame objects indexed by frame number.
  nRows : int
      Number of rows in each image.
  nCols : int
      Number of columns in each image.

  Returns
  -------
  dict
      Updated dictionary of Frame objects containing only clusters with
      neighboring-slice overlap.
  """
  #Get unique stacks i.e. lists of frames with same img_x, img_y
  frame_stacks = get_unique_stack_frame_nums(cluster_info).values()

  #Track how many clusters are removed
  nRemoved=0

  for stack in frame_stacks:
    #Sort stack by Z      
    stack.sort(key=lambda frameNum: cluster_info[frameNum].img_z)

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

      #Stores the clusters we keep because they have a neighboring pix
      keep_mask = np.zeros(len(labels),dtype=bool)

      #Step through clusters
      unique_labels = np.unique(labels)
      for label in unique_labels:
        #Get the coords belonging to this label
        cluster_mask = (labels==label)
        cluster_coords = coords[cluster_mask]

        #Keep the entire cluster if any of its pixels overlap a neighboring frame
        if np.any(overlapFrame[cluster_coords[:,0],cluster_coords[:,1]]):
          keep_mask[cluster_mask] = True
        else:
          nRemoved+=1

      #Remove labels and coords for clusters with no neighboring-frame overlap
      cluster_info[frameNum].coords = coords[keep_mask]
      cluster_info[frameNum].labels = labels[keep_mask]

  print(f"Removed {nRemoved} clusters without events in neighboring frames")
  return cluster_info

def bridge_neighboring_clusters(cluster_info,nRows,nCols,max_distance_px):
  #Get unique stacks i.e. lists of frames with same img_x, img_y
  frame_stacks = get_unique_stack_frame_nums(cluster_info).values()

  print("Bridging neighboring clusters")

  #Save original coords so bridges added in one frame don't feed into the next
  original_coords = {frameNum:frame.coords.copy() for frameNum,frame in cluster_info.items()}

  #Growing each blob by half the bridge distance makes blobs within the bridge distance touch
  grow_radius = max_distance_px/2.

  #Track how many groups are bridged
  nBridged=0

  for stack in frame_stacks:
    #Sort stack by Z
    stack.sort(key=lambda frameNum: cluster_info[frameNum].img_z)

    #Step through frameNum
    for iframe,frameNum in enumerate(stack):
      coords = cluster_info[frameNum].coords
      labels = cluster_info[frameNum].labels

      if len(coords)==0:
        continue

      #Project original clusters from this frame and its neighbors onto one image
      stackedFrame = np.zeros((nRows,nCols),dtype=bool)
      for jframe in range(max(0,iframe-1),min(len(stack),iframe+2)):
        stackedCoords = original_coords[stack[jframe]]
        stackedFrame[stackedCoords[:,0],stackedCoords[:,1]] = True

      #Grow blobs by half the bridge distance. Blobs that now touch form a group
      grown_mask = ndimage.distance_transform_edt(~stackedFrame) <= grow_radius
      group_map,__ = ndimage.label(grown_mask,structure=np.ones((3,3),dtype=bool))
      group_slices = ndimage.find_objects(group_map)

      #Holds added hull pixels and the label of the group each has been bridged under
      new_coords = [coords]
      new_labels = [labels.copy()]
      bridged_groups = {}

      #Step through clusters
      for label in np.unique(labels):
        cluster_mask = (labels==label)
        first_pix = coords[cluster_mask][0]
        group = group_map[first_pix[0],first_pix[1]]

        #Group already bridged by an earlier cluster in this frame. Merge this cluster into it
        if group in bridged_groups:
          new_labels[0][cluster_mask] = bridged_groups[group]
          continue

        #Crop to the group's bounding box, get the group's original (un-grown) pixels
        group_slice = group_slices[group-1]
        group_pix = stackedFrame[group_slice] & (group_map[group_slice]==group)

        #Fill the gap between blobs with the convex hull of the group's pixels
        hull = morphology.convex_hull_image(group_pix)
        hull_coords = np.argwhere(hull) + np.array([group_slice[0].start,group_slice[1].start])

        new_coords.append(hull_coords)
        new_labels.append(np.full(len(hull_coords),label,dtype=labels.dtype))
        bridged_groups[group] = label
        nBridged+=1

      #Combine, removing duplicate pixels. Original pixels come first so they keep their label if duplicated
      all_coords = np.concatenate(new_coords)
      all_labels = np.concatenate(new_labels)
      __,unique_idx = np.unique(all_coords,axis=0,return_index=True)
      unique_idx = np.sort(unique_idx)

      cluster_info[frameNum].coords = all_coords[unique_idx]
      cluster_info[frameNum].labels = all_labels[unique_idx]

  print(f"Bridged {nBridged} groups of clusters within {max_distance_px} pixels in neighboring frames")
  return cluster_info


def find_clusters(img):
  """
  Find and label candidate signal clusters in a 2D image.

  The image is dark-subtracted, if a dark frame is provided, and isolated
  hot pixels are corrected. The image background is then estimated using
  either the median-filter or conditional-moving-average (CMA) method and
  subtracted from the image. The residual image is Gaussian blurred and
  hysteresis thresholding is used to identify candidate signal pixels.
  The resulting threshold mask is optionally dilated, and connected pixels
  are assigned cluster labels.

  If metadata-only processing is enabled, the function returns after
  background subtraction without performing thresholding or clustering.

  Parameters
  ----------
  img : numpy.ndarray
      Input 2D image. The array is modified in place during processing.

  Returns
  -------
  dict
      Dictionary containing the clustering results and image metadata with
      the following entries:

      coords : numpy.ndarray
          Integer array with shape (n_pixels, 2) containing clustered pixel
          coordinates as (row, column).
      labels : numpy.ndarray
          Integer array with shape (n_pixels,) containing the cluster label
          associated with each coordinate.
      baseline_estimate : float
          Median value of the estimated image background.
      residual_stdev_estimate : float
          MAD standard deviation of the background-subtracted image before
          the Gaussian blur used for thresholding.
      n_hot_pixels : int
          Number of hot pixels identified and corrected.
  """
  img = img.astype(np.float32)
  #Set-up
  CONFIG = GLOBALS_DICT["CONFIG"]

  #Holds images at various states of processing. Only filled if PLOT_CLUSTERS is set.
  plot_images = {"raw":None,"dark_and_hot_pix_corrected":None,"bgnd_estimate":None,"bgnd_subtracted":None,"blurred":None,"threshold_mask":None,"coords":None,"labels":None}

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
  img,n_hot_pixels = clean_hot_pixels_median_spike(img,nSigma=CONFIG["hotPixels_nSigma"],threshold=CONFIG["hotPixels_threshold"])

  #Store the hox pixel corrected and dark-corrected image
  if GLOBALS_DICT["PLOT_CLUSTERS"]: 
    plot_images["dark_and_hot_pix_corrected"] = img.copy()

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

  #Removed this since our pre-blur thresholding does pretty well
  #Dilate threshold mask
  #if CONFIG["threshold_mask_dilate_size"]>0:
  #  threshold_mask = ndimage.binary_dilation(threshold_mask,structure=np.ones((2*CONFIG["threshold_mask_dilate_size"]+1,2*CONFIG["threshold_mask_dilate_size"]+1),dtype=bool))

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

def integrate_clusters(frame):
  """
  Integrate previously identified signal pixels and calculate image metadata.

  The original image is reloaded and corrected for the dark frame and hot
  pixels. A Gaussian   interpolation of the unmasked pixels is used to estimate 
  and subtract the image background.

  The background-subtracted intensity of each pixel in ``frame.coords`` is
  returned. The image baseline is estimated from corrected, unmasked
  background pixels, and the residual noise is estimated from unmasked pixels
  after background subtraction.

  Parameters
  ----------
  frame : Frame
      Frame object containing the frame number, cluster coordinates, and
      cluster labels.

  Returns
  -------
  dict
      Dictionary containing the integration results and image metadata with
      the following entries:

      frameNum : int
          Frame number corresponding to the integrated image.
      intensities : numpy.ndarray
          Background-subtracted intensity corresponding to each coordinate
          in ``frame.coords``.
      baseline_estimate : float
          Median intensity of the corrected image using only unmasked
          background pixels.
      residual_stdev_estimate : float
          MAD standard deviation of the background-subtracted image using
          only unmasked background pixels.
      n_hot_pixels : int
          Number of hot pixels identified and corrected.
  """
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
  img,n_hot_pixels = clean_hot_pixels_median_spike(img,nSigma=CONFIG["hotPixels_nSigma"],threshold=CONFIG["hotPixels_threshold"])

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

def calc_cluster_quantities(frame,length_threshold_sigma=2):
  """
  Calculate 2D quantities for each cluster in a frame.

  The total background-subtracted intensity and peak pixel intensity are
  calculated using all pixels in each cluster. The 2D track length is
  estimated as the maximum separation between cluster pixels whose
  background-subtracted intensity exceeds a specified multiple of the
  residual image noise.

  Parameters
  ----------
  frame : Frame
      Frame object containing cluster coordinates, labels, integrated pixel
      intensities, and the residual image noise estimate.
  length_threshold_sigma : float, optional
      Minimum pixel intensity, in units of the residual image standard
      deviation, required for a pixel to be included in the track-length
      calculation.

  Returns
  -------
  None
  """
  cluster_labels = np.unique(frame.labels)

  pixel_size_um = frame.pixel_size_um
  frame.cluster_labels = cluster_labels
  frame.cluster_integrals = np.empty(len(cluster_labels),dtype=np.float32)
  frame.cluster_peaks = np.empty(len(cluster_labels),dtype=np.float32)
  frame.cluster_lengths_um = np.empty(len(cluster_labels),dtype=np.float32)
  frame.cluster_sizes_um2 = np.empty(len(cluster_labels),dtype=np.float32)
  frame.cluster_x_sizes_um = np.empty(len(cluster_labels),dtype=np.float32)
  frame.cluster_y_sizes_um = np.empty(len(cluster_labels),dtype=np.float32)

  for i,label in enumerate(cluster_labels):
    cluster_mask = (frame.labels==label)
    cluster_coords = frame.coords[cluster_mask]
    cluster_intensities = frame.intensities[cluster_mask]

    #Calculate integrals
    frame.cluster_integrals[i] = np.sum(cluster_intensities)

    #Calculate peak pixels
    frame.cluster_peaks[i] = np.max(cluster_intensities)

    #Calculate track length, removing pixels below noise threshold
    length_threshold = length_threshold_sigma*frame.residual_stdev_estimate
    track_coords = cluster_coords[cluster_intensities>length_threshold]
    if len(track_coords)>1:
      frame.cluster_lengths_um[i] = np.max(pdist(track_coords))*pixel_size_um
    else:
      frame.cluster_lengths_um[i] = 0

    #Calculate size after removing pixels below threshold
    frame.cluster_sizes_um2[i] = len(track_coords)*pixel_size_um*pixel_size_um

    #Calculate x and y dims
    if len(track_coords)>0:
      frame.cluster_x_sizes_um[i] = (np.ptp(track_coords[:,1]) + 1) * pixel_size_um
      frame.cluster_y_sizes_um[i] = (np.ptp(track_coords[:,0]) + 1) * pixel_size_um
    else:
      frame.cluster_x_sizes_um[i] = 0
      frame.cluster_y_sizes_um[i] = 0

#TODO update
def filter_clusters_by_integral_threshold(coords,labels,img,threshold=750):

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

def filter_clusters_by_max_size(coords,labels,max_cluster_size=500):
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