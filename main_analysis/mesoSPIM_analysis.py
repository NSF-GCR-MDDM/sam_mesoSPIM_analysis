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

#Globals used in multiprocessing calls
INP_FILENAME = None
DARK_FRAME = None
CONFIG = None

#FLAGS
ENABLE_PLOTTING = False
METADATA_ONLY = False

#Load globals when initializing a threaded worker
def init_worker(inp_filename,dark_frame,config,enable_plotting,metadata_only):
  global INP_FILENAME,DARK_FRAME, CONFIG, ENABLE_PLOTTING, METADATA_ONLY
  DARK_FRAME = dark_frame
  INP_FILENAME = inp_filename
  CONFIG = config
  ENABLE_PLOTTING = enable_plotting
  METADATA_ONLY = metadata_only

#Main analysis routine
def processImage(frameNum):
  ##pen file
  with h5py.File(INP_FILENAME, "r") as f:

    #1. Get light frame
    img = f["data"][frameNum].astype(np.float32)
    if ENABLE_PLOTTING:
      raw_image = img.copy()

    #2. Subtract dark, if possible
    if DARK_FRAME is not None:
      img -= DARK_FRAME
    if ENABLE_PLOTTING:
      dark_sub_image = img.copy()

    #3. Remove hot pixels
    nSigma = CONFIG["removeHotPixels_nSigma"]
    threshold = CONFIG["removeHotPixels_threshold"]
    img,hot_pixels = img_utils.removeHotPixels_medianSpike(img,nSigma=nSigma,threshold=threshold)
    if ENABLE_PLOTTING:
      hot_pix_cor_image = img.copy()

    #4. Estimate background using median + gaussian filter, subtract from img. Estimate background level
    median_kernel_size = CONFIG["bgnd_estimate_median_kernel_size"]
    gaussian_kernel_sigma = CONFIG["bgnd_estimate_gaussian_kernel_sigma"]
    downsample = CONFIG["bgnd_estimate_downsample"]
    bgnd = img_utils.estimateBackground(img,median_filter_kernel=median_kernel_size,gaussian_filter_sigma=gaussian_kernel_sigma,downsample=downsample)
    tmp_img = img - bgnd

    baseline_estimate = np.nanmedian(bgnd)
    residual_stdev_estimate = mad_std(tmp_img, ignore_nan=True)
    
    if METADATA_ONLY:
      return np.array([]), np.empty((0,2), dtype=int), np.array([]), hot_pixels, baseline_estimate, residual_stdev_estimate, frameNum
    
    #5. Find signal pixels - we're using hysteresis thresholding now, but aren't sure if this is optimal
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

    #6. DBSCAN clustering to bridge non-contiguous track pixels
    eps = CONFIG["DBSCAN_eps"]
    min_samples = CONFIG["DBSCAN_min_samples"]
    dilate_size = CONFIG["DBSCAN_dilate_size"]
    coords,labels = img_utils.getClustersDBSCAN(threshold_mask,eps=eps,min_samples=min_samples)
    coords,labels = img_utils.dilateClusters(coords,labels,tmp_img.shape,dilate_size=dilate_size)

    #7. Mask signal regions
    background_mask = np.full(tmp_img.shape, True, dtype=bool)
    for row, col in coords:
      background_mask[row, col] = False

    #8. Interpolate bgnd under pixels
    if (np.any(np.sum(background_mask, axis=1) == 0) or np.any(np.sum(background_mask, axis=0) == 0)):
      return np.array([]),np.empty((0,2), dtype=int), np.array([]), hot_pixels, baseline_estimate, residual_stdev_estimate, frameNum
    
    sigma = CONFIG["bgnd_interpolation_sigma"]
    interp_bgnd_frame = img_utils.interpolateBgnds(img,background_mask,sigma=sigma)
    
    #10. subtract bgnd
    img -= interp_bgnd_frame

    #12. Cut out signals based on intensity to avoid later clustering on noise
    #Set cluster integrated cluster requirement of 500 
    threshold = CONFIG["cluster_integral_threshold"]
    coords,labels = img_utils.filterClustersByThreshold(coords,labels,img,threshold=500)

    #Cut out clusters by max size
    max_size = CONFIG["cluster_max_size"]
    if max_size>0:
      coords,labels = img_utils.filterClustersByMaxSize(coords,labels,max_cluster_size=max_size)

    #Integrate
    pixel_brightnesses = img[coords[:,0], coords[:,1]]

    if ENABLE_PLOTTING:
      print(baseline_estimate,residual_stdev_estimate)
      #plotting_utils.plotClusterBrightnessHistogram(coords, labels, img, bins=100, log=False)
      plotting_utils.showPlots(frameNum,raw=raw_image,dark_sub=dark_sub_image,hot_pixel_corr=hot_pix_cor_image,bgnd=bgnd,bgnd_sub_image=tmp_img,
                               threshold_mask=threshold_mask,coords=coords,labels=labels,background_mask=background_mask,interp_bgnd_frame=interp_bgnd_frame,final=img,kept_coords=coords,kept_labels=labels)

  
  #print(baseline_std_estimate/baseline_std)
  return labels, coords, pixel_brightnesses, hot_pixels, baseline_estimate, residual_stdev_estimate, frameNum

if __name__=="__main__":
  #Parse arguments
  nImages,inp_filename,out_filename,dark_filename,startFrame,endFrame,config,enable_plotting,metadata_only = io_utils.parseArgs()
  
  #0. Generate dark
  if dark_filename is not None:
    dark_file = h5py.File(dark_filename,"r")
    darks = dark_file["data"]
    dark_frame = img_utils.combineDarks(darks)
    dark_file.close()
  else:
    dark_frame = None

  if enable_plotting: 
    #Sequential plotting for debugging
    results = []
    INP_FILENAME = inp_filename
    DARK_FRAME = dark_frame
    CONFIG = config
    ENABLE_PLOTTING = enable_plotting
    METADATA_ONLY = metadata_only
    for frameNum in tqdm.tqdm(range(startFrame, endFrame)):
      results.append(processImage(frameNum))
  else:
    #Multiprocessing loop
    with mp.Pool(initializer=init_worker, initargs=(inp_filename,dark_frame,config,enable_plotting,metadata_only)) as pool:
      results = []
      for r in tqdm.tqdm(pool.imap(processImage, range(startFrame,endFrame)), total=(endFrame-startFrame)):
        results.append(r)

    io_utils.WriteToFile(inp_filename,out_filename,results,startFrame,endFrame)