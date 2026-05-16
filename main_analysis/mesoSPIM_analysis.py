#Generic script for analyzing mesospim data
import multiprocessing as mp
import io_utils
import numpy as np
import tqdm
import h5py
import matplotlib.pyplot as plt
from astropy.stats import mad_std
from scipy import ndimage
from skimage import morphology
import img_utils, plotting_utils
from skimage.segmentation import find_boundaries

#Globals used in multiprocessing calls
GLOBALS_DICT = None
def init_worker(globals_dict):
  global GLOBALS_DICT
  GLOBALS_DICT = globals_dict

#Main analysis routine
def processImage(frameNum):
  #Set-up
  CONFIG = GLOBALS_DICT["CONFIG"]
  plot_images = {"frameNum":frameNum} #Holds images at various states if ENABLE_PLOTTING is true

  #1. Get LIGHT FRAME
  if frameNum == None:
    img = GLOBALS_DICT["STACKED_IMG"]
  else:
    f = h5py.File(GLOBALS_DICT["INPUT_FILENAME"], "r")
    img = f["data"][frameNum].astype(np.float32)
  #Make a copy, for plotting raw images if requirested
  plot_images["raw"] = img.copy()

  #2. Subtract dark, if possible
  if GLOBALS_DICT["DARK_FRAME"] is not None:
    img -= GLOBALS_DICT["DARK_FRAME"] 
    plot_images["dark_subtracted"] = img.copy()

  #3. Remove hot pixels
  nSigma = CONFIG["removeHotPixels_nSigma"]
  threshold = CONFIG["removeHotPixels_threshold"]
  img,hot_pixels = img_utils.removeHotPixels_medianSpike(img,nSigma=nSigma,threshold=threshold)
  plot_images["hot_pix_corrected"] = img.copy()

  #4. Either find clusters or use global clusters
  if GLOBALS_DICT["CLUSTER_COORDS"] is None:
    #4a. Estimate background using median + gaussian filter, subtract from img. Estimate background level
    median_kernel_size = CONFIG["bgnd_estimate_median_kernel_size"]
    gaussian_kernel_sigma = CONFIG["bgnd_estimate_gaussian_kernel_sigma"]
    downsample = CONFIG["bgnd_estimate_downsample"]
    bgnd = img_utils.estimateBackground(img,median_filter_kernel=median_kernel_size,gaussian_filter_sigma=gaussian_kernel_sigma,downsample=downsample)
    tmp_img = img - bgnd

    plot_images["bgnd_estimate"] = bgnd
    plot_images["bgnd_estimate_subtracted"] = tmp_img.copy()

    baseline_estimate = np.nanmedian(bgnd)
    residual_stdev_estimate = mad_std(tmp_img, ignore_nan=True)

    if GLOBALS_DICT["METADATA_ONLY"]:
      return np.array([]), np.empty((0,2), dtype=int), np.array([]), hot_pixels, baseline_estimate, residual_stdev_estimate, frameNum
    
    #4b. Find signal pixels - we're using hysteresis thresholding now, but aren't sure if this is optimal
    #Apply gaussian blur before thresholding to average out noise
    sigma = CONFIG["hysteresis_pre_blur_sigma"]
    tmp_img = ndimage.gaussian_filter(tmp_img, sigma=sigma)

    blurred_noise = mad_std(tmp_img, ignore_nan=True)
    low_sigma = CONFIG["hysteresis_low_sigma"]
    high_sigma = CONFIG["hysteresis_high_sigma"]
    min_seed_size = CONFIG["hysteresis_min_seed_size"]

    low = low_sigma * blurred_noise
    high = high_sigma * blurred_noise
    threshold_mask = img_utils.computeThresholdMask(tmp_img,low,high,min_seed_size)
    plot_images["threshold_mask"] = threshold_mask


    #4c. DBSCAN clustering to bridge non-contiguous track pixels
    eps = CONFIG["DBSCAN_eps"]
    min_samples = CONFIG["DBSCAN_min_samples"]
    dilate_size = CONFIG["DBSCAN_dilate_size"]
    coords,labels = img_utils.getClustersDBSCAN(threshold_mask,eps=eps,min_samples=min_samples)
    coords,labels = img_utils.dilateClusters(coords,labels,tmp_img.shape,dilate_size=dilate_size)
  else:
    #4a. load global cluster coords, labels
    coords = GLOBALS_DICT["CLUSTER_COORDS"]
    labels = GLOBALS_DICT["CLUSTER_LABELS"]

  #5. Mask signal regions
  background_mask = np.full(img.shape, True, dtype=bool)
  for row, col in coords:
    background_mask[row, col] = False
  signal_mask = ~background_mask
  bgnd_mask_dilate_size = CONFIG["bgnd_mask_dilate_size"]
  signal_mask = ndimage.binary_dilation(signal_mask,structure=np.ones((bgnd_mask_dilate_size, bgnd_mask_dilate_size), dtype=bool))
  background_mask = ~signal_mask
  plot_images["background_mask"] = background_mask

  #We need to calculate a bgnd if we have fixed cluster coords
  if GLOBALS_DICT["CLUSTER_COORDS"] is not None:
    baseline_estimate = np.nanmedian(img[background_mask])
    residual_stdev_estimate = mad_std(img[background_mask], ignore_nan=True)
    if GLOBALS_DICT["METADATA_ONLY"]:      
      return np.array([]), np.empty((0,2), dtype=int), np.array([]), hot_pixels, baseline_estimate, residual_stdev_estimate, frameNum

  #6. Interpolate bgnd under pixels
  sigma = CONFIG["bgnd_interpolation_sigma"]
  interp_bgnd_frame = img_utils.interpolateBgnds(img,background_mask,sigma=sigma)
  plot_images["interp_bgnd_frame"] = interp_bgnd_frame

  #7. subtract bgnd
  img -= interp_bgnd_frame
  plot_images["final"] = img

  #8. Cut out signals based on intensity to avoid later clustering on noise
  #Set cluster integrated cluster requirement of 500 
  if GLOBALS_DICT["CLUSTER_COORDS"] is None:
    threshold = CONFIG["cluster_integral_threshold"]
    coords,labels = img_utils.filterClustersByThreshold(coords,labels,img,threshold=500)

    #9. Cut out clusters by max size
    max_size = CONFIG["cluster_max_size"]
    if max_size>0:
      coords,labels = img_utils.filterClustersByMaxSize(coords,labels,max_cluster_size=max_size)

  #10.Integrate
  pixel_brightnesses = img[coords[:,0], coords[:,1]]

  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    print(len(coords),len(labels))
    plot_images["coords"] = coords
    plot_images["labels"] = labels
    plotting_utils.showPlots(plot_images)

  if frameNum is not None:
    f.close()

  #print(baseline_std_estimate/baseline_std)
  return labels, coords, pixel_brightnesses, hot_pixels, baseline_estimate, residual_stdev_estimate, frameNum

if __name__=="__main__":
  #Defaults
  GLOBALS_DICT = {
    "DARK_FRAME":None,
    "METADATA_ONLY": False,
    "ENABLE_PLOTTING": False,
    "CONFIG": None,
    "INPUT_FILENAME": None,
    "STACKED_IMG":None,
    "CLUSTER_COORDS": None,
    "CLUSTER_LABELS": None
  }

  #Parse arguments
  io_args = io_utils.parseArgs()
  input_filename = io_args["input_filename"]
  output_filename = io_args["output_filename"]
  dark_filename = io_args["dark_filename"]
  start_frame_num = io_args["start_frame_num"]
  end_frame_num = io_args["end_frame_num"]
  config_args = io_args["config_args"]
  enable_plotting_flag = io_args["enable_plotting_flag"]
  metadata_only_flag = io_args["metadata_only_flag"]
  stacked_frame_range = io_args["stacked_frame_range"]

  #0. Generate dark
  if dark_filename is not None:
    dark_file = h5py.File(dark_filename,"r")
    darks = dark_file["data"]
    GLOBALS_DICT["DARK_FRAME"] = img_utils.combineDarks(darks)
    dark_file.close()

  #1. Flags/config
  GLOBALS_DICT["CONFIG"] = config_args
  GLOBALS_DICT["INPUT_FILENAME"] = input_filename
  if enable_plotting_flag:
    GLOBALS_DICT["ENABLE_PLOTTING"] = True
  if metadata_only_flag:
    GLOBALS_DICT["METADATA_ONLY"] = True

  #2. Reconstruction flow
  if None not in stacked_frame_range:
    #Stack images
    GLOBALS_DICT["STACKED_IMG"] = img_utils.makeStackedImage(input_filename,stacked_frame_range[0],stacked_frame_range[1])
    init_worker(GLOBALS_DICT)
    results = processImage(None)
    GLOBALS_DICT["CLUSTER_LABELS"] = results[0]
    GLOBALS_DICT["CLUSTER_COORDS"] = results[1]
    GLOBALS_DICT["STACKED_IMG"] = None
    
  if GLOBALS_DICT["ENABLE_PLOTTING"]: 
    #Sequential plotting for debugging
    results = []
    for frameNum in tqdm.tqdm(range(start_frame_num, end_frame_num)):
      results.append(processImage(frameNum))
  else:
    #Multiprocessing loop
    with mp.Pool(initializer=init_worker, initargs=(GLOBALS_DICT,)) as pool:
      results = []
      for r in tqdm.tqdm(pool.imap(processImage, range(start_frame_num,end_frame_num)), total=(end_frame_num-start_frame_num)):
        results.append(r)

    io_utils.WriteToFile(input_filename,output_filename,results,start_frame_num,end_frame_num)