########################################################################################
## ANALYSIS PIPELINE STATUS
########################################################################################
#
# CURRENT PIPELINE:
#
# 1. Read frame metadata and initialize frame_info
#
# 2. find2DClusters()
#    - Load one image
#    - Dark subtraction
#    - Hot-pixel correction
#    - Initial background subtraction
#    - Hysteresis thresholding
#    - Threshold-mask dilation
#    - Connected-component labeling
#
# 3. FilterSingleFrameClusters()
#    - Group frames by img_x,img_y
#    - Sort each stack by img_z
#    - Remove 2D clusters with no overlap in either neighboring slice
#
# 4. AddSingleSlice3DDilation()
#    - NEXT STEP
#    - OR together the original filtered masks from z-1, z, and z+1
#    - Do not propagate already-dilated masks through the stack
#    - Recalculate connected-component labels in each resulting frame
#
# 5. integrateClusters()
#    - Reload original image
#    - Dark subtraction
#    - Hot-pixel correction
#    - Mask surviving signal pixels
#    - Interpolate background under signal regions
#    - Background subtraction
#    - Store brightness for each surviving pixel
#
# 6. WriteToFile()
#    - Restore and verify output using the current frame_info format
#
# REMAINING WORK:
# - Implement AddSingleSlice3DDilation()
# - Restore and test WriteToFile()
# - Check existing code for bugs
# - Add option to save clusters rejected by FilterSingleFrameClusters()
#
# SEPARATE CODE:
# - 3D clustering and PSF deconvolution
# - Interactive 3D viewing of clusters
# - Image registration
#
########################################################################################

#Generic script for analyzing mesospim data
import multiprocessing as mp
import numpy as np
import tqdm
import h5py
from astropy.stats import mad_std
from scipy import ndimage
import img_utils, plotting_utils, io_utils
from scipy.ndimage import gaussian_filter
import os

#Debugging
'''
import psutil
process = psutil.Process(os.getpid())
import time
def printMemory(label):
  print(f"{label}: {process.memory_info().rss/1024**3:.2f} GB")
'''

#Globals used in multiprocessing calls
GLOBALS_DICT = None
def init_worker(globals_dict):
  global GLOBALS_DICT
  GLOBALS_DICT = globals_dict

########################################################################################
########################################################################################
########################################################################################
#Find clusters in image specified by frame number. If frameNumbers is more than one element, stack the frames and then use that stack to find clusters.
#Returns a dict containing the clustered pixels and labels for each frame, along with some metadata about the frame.
def findClusters(frameNum):
  #Set-up
  CONFIG = GLOBALS_DICT["CONFIG"]

  ######################
  ##1. Get light frame##
  ######################
  #If a list of frames is passed in, stack them to form a single frame
  if isinstance(frameNum,list):
    img = img_utils.makeStackedImages(GLOBALS_DICT["INPUT_FILENAME"],frameNum).astype(np.float32)
  #Otherwise open the file and get the individual frame
  else:
    with h5py.File(GLOBALS_DICT["INPUT_FILENAME"], "r") as f:
      img = f["data"][frameNum].astype(np.float32)

  #Holds images at various states of processing. Only filled if ENABLE_PLOTTING is set.
  plot_images = {"frameNum":frameNum,
                 "raw":None,"dark_and_hot_pix_corrected":None,
                 "bgnd_estimate":None,"bgnd_subtracted":None,"blurred":None,
                 "threshold_mask":None,"coords":None,"labels":None}

  #Store the raw image
  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    plot_images["raw"] = img.copy()

  ##################################
  ##2. Subtract dark, if requested##
  ##################################
  if GLOBALS_DICT["DARK_FRAME"] is not None:
    img -= GLOBALS_DICT["DARK_FRAME"] 

  ###########################
  ##3. Deal with hot pixels##
  ###########################
  img,n_hot_pixels = img_utils.cleanHotPixels_medianSpike(img,
                                                         nSigma=CONFIG["hotPixels_nSigma"],
                                                         threshold=CONFIG["hotPixels_threshold"])

  #Store the hox pixel corrected and dark-corrected image
  if GLOBALS_DICT["ENABLE_PLOTTING"]: 
    plot_images["dark_and_hot_pix_corrected"] = img.copy()

  ##########################
  ##4. Estimate background##
  ##########################
  #Two approaches being tested: Median filter, and 2D CMA filter
  #Median - more of a standard algorithm
  if CONFIG["bgnd_estimate_type"]=="median":
    bgnd = img_utils.estimateBackground(img,
                                        median_filter_kernel=CONFIG["median_kernel_size"],
                                        gaussian_filter_sigma=CONFIG["median_blur_sigma"],
                                        downsample=CONFIG["median_downsample"])
  #CMA - seems to be working better, quicker.
  elif CONFIG["bgnd_estimate_type"]=="cma":
    bgnd = img_utils.estimateBgndCMA(img,
                                     halfwidth=CONFIG["cma_halfwidth"],
                                     reject_threshold=CONFIG["cma_reject_thresh"])
    #We apply this outside our bgnd estimae so we can accelerate the CMA filtering using numba
    bgnd = gaussian_filter(bgnd, sigma=CONFIG["cma_blur_sigma"])
  
  #Subtract the bgnd
  img -= bgnd

  #Estimate background level, standard deviation
  baseline_estimate = np.nanmedian(bgnd)
  residual_stdev_estimate = mad_std(img, ignore_nan=True)

  #Store the background estimate, if plotting
  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    plot_images["bgnd_estimate"] = bgnd
    plot_images["bgnd_subtracted"] = img.copy()

  #If we are only calculating baseline/dev, we can return
  if GLOBALS_DICT["METADATA_ONLY"]:
    return {
      "frameNum":frameNum,
      "coords":np.empty((0,2), dtype=int),
      "labels":np.empty((0,), dtype=int),
      "baseline_estimate":baseline_estimate,
      "residual_stdev_estimate":residual_stdev_estimate,
      "n_hot_pixels":n_hot_pixels,
    }
  
  ######################################
  ##5. Threshold to find signal pixels##
  ######################################
  #Apply gaussian blur before thresholding to average out noise
  img = ndimage.gaussian_filter(img, sigma=CONFIG["hysteresis_pre_blur_sigma"])
  
  #Compute hysteresis threshold mask
  blurred_noise = mad_std(img, ignore_nan=True) #Different from residual_stdev_estimate since we did a gaussian blur first
  threshold_mask = img_utils.computeThresholdMask(img,
                                                  CONFIG["hysteresis_low_sigma"]*blurred_noise,
                                                  CONFIG["hysteresis_high_sigma"]*blurred_noise,
                                                  CONFIG["hysteresis_min_seed_size"])
  
  #Dilate threshold mask
  if CONFIG["threshold_mask_dilate_size"]>0:
    threshold_mask = ndimage.binary_dilation(threshold_mask,
                                           structure=np.ones((2*CONFIG["threshold_mask_dilate_size"]+1,2*CONFIG["threshold_mask_dilate_size"]+1),
                                           dtype=bool))

  #Store blurred and threshold mask if plotting
  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    plot_images["blurred"] = img.copy()
    plot_images["threshold_mask"] = threshold_mask

  ################
  ##6 clustering##
  ################
  #Cluster to join non-contiguous pixels into clusters
  coords,labels = img_utils.getClustersConnectedComponents(threshold_mask)

  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    plot_images["coords"] = coords
    plot_images["labels"] = labels
    plotting_utils.showPlots(plot_images)

  ##########
  ##Return##
  ##########
  return {"frameNum":frameNum,
          "coords":coords,
          "labels":labels,
          "baseline_estimate":baseline_estimate,
          "residual_stdev_estimate":residual_stdev_estimate,
          "n_hot_pixels":n_hot_pixels}

########################################################################################
########################################################################################
########################################################################################
#Takes frames and pre-existing clusters, and integrates them. First does dark/hot pixel correction. Then
#masks cluster regions, interpolates bgnd, and integrates. 
def integrateClusters(frame_info):
  #Set-up
  CONFIG = GLOBALS_DICT["CONFIG"]
  frameNum = frame_info["frameNum"]
  coords = frame_info["coords"]
  labels = frame_info["labels"]

  ######################
  ##1. Get light frame##
  ######################
  with h5py.File(GLOBALS_DICT["INPUT_FILENAME"], "r") as f:
    img = f["data"][frameNum].astype(np.float32)

    #Holds images at various states of processing
    plot_images = {"frameNum":frameNum,
                  "raw":None,"dark_and_hot_pix_corrected":None,
                  "masked":None,"bgnd":None,"bgnd_subtracted":None}
    
    if GLOBALS_DICT["ENABLE_PLOTTING"]:
      plot_images["raw"] = img.copy()

    ##################################
    ##2. Subtract dark, if requested##
    ##################################
    if GLOBALS_DICT["DARK_FRAME"] is not None:
      img -= GLOBALS_DICT["DARK_FRAME"] 

    ###########################
    ##3. Deal with hot pixels##
    ###########################
    img,n_hot_pixels = img_utils.cleanHotPixels_medianSpike(img,
                                                            nSigma=CONFIG["hotPixels_nSigma"],
                                                            threshold=CONFIG["hotPixels_threshold"])
  
    if GLOBALS_DICT["ENABLE_PLOTTING"]: 
      plot_images["dark_and_hot_pix_corrected"] = img.copy()

    ##########################
    ##4. Mask signal regions##
    ##########################
    background_mask = np.full(img.shape,True,dtype=bool)

    if len(coords)>0:
      background_mask[coords[:,0],coords[:,1]] = False

    signal_mask = ~background_mask
    bgnd_mask_dilate_size = CONFIG["bgnd_mask_dilate_size"]
    signal_mask = ndimage.binary_dilation(
        signal_mask,
        structure=np.ones((bgnd_mask_dilate_size,bgnd_mask_dilate_size),dtype=bool)
    )
    background_mask = ~signal_mask

    if GLOBALS_DICT["ENABLE_PLOTTING"]:
      plot_images["masked"] = background_mask

    #Calculate baseline and residual noise using only background pixels
    baseline_estimate = np.nanmedian(img[background_mask])
    residual_stdev_estimate = mad_std(img[background_mask],ignore_nan=True)

    ####################################
    ##5. Interpolate bgnd under pixels##
    ####################################
    sigma = CONFIG["bgnd_interpolation_sigma"]
    interp_bgnd_frame = img_utils.interpolateBgnds(img,background_mask,sigma=sigma)

    if GLOBALS_DICT["ENABLE_PLOTTING"]:
      plot_images["bgnd"] = interp_bgnd_frame

    ####################
    ##7. subtract bgnd##
    ####################
    img -= interp_bgnd_frame

    if GLOBALS_DICT["ENABLE_PLOTTING"]:
      plot_images["bgnd_subtracted"] = img

    ################
    ##8. Integrate##
    ################
    pixel_brightnesses = img[coords[:,0],coords[:,1]]

    if GLOBALS_DICT["ENABLE_PLOTTING"]:
      print(len(coords),len(labels))
      plot_images["coords"] = coords
      plot_images["labels"] = labels
      plotting_utils.showIntegralPlots(plot_images)

    #Set brightness in frame_info for these coords/labels
    frame_info["pixel_brightnesses"] = pixel_brightnesses
    
    #Overwrite bgnd, stdev, n_hot_pixels
    frame_info["baseline_estimate"] = baseline_estimate
    frame_info["residual_stdev_estimate"] = residual_stdev_estimate
    frame_info["n_hot_pixels"] = n_hot_pixels

  return frame_info

########################################################################################
########################################################################################
########################################################################################
########################################################################################
########################################################################################
########################################################################################

#################
##MAIN FUNCTION##
#################
if __name__=="__main__":
  #Defaults
  GLOBALS_DICT = {"DARK_FRAME":None,"METADATA_ONLY": False,"ENABLE_PLOTTING": False,"CONFIG": None,"INPUT_FILENAME": None}

  ######################
  ##0. Parse arguments##
  ######################
  io_args = io_utils.parseArgs()
  input_filename = io_args["input_filename"]
  output_filename = io_args["output_filename"]
  dark_filename = io_args["dark_filename"]
  start_frame_num = io_args["start_frame_num"]
  end_frame_num = io_args["end_frame_num"]
  config_args = io_args["config_args"]
  enable_plotting_flag = io_args["enable_plotting_flag"]
  metadata_only_flag = io_args["metadata_only_flag"]
  stack_frames_flag = io_args["stack_frames_flag"]

  ########################################
  ##1. Generate dark frame, if requested##
  ########################################
  if dark_filename is not None:
    dark_file = h5py.File(dark_filename,"r")
    darks = dark_file["data"]
    GLOBALS_DICT["DARK_FRAME"] = img_utils.combineDarks(darks)
    dark_file.close() 

  ##########################
  ##2. Set flags & globals##
  ##########################
  GLOBALS_DICT["CONFIG"] = config_args
  GLOBALS_DICT["INPUT_FILENAME"] = input_filename
  #Plotting
  if enable_plotting_flag:
    GLOBALS_DICT["ENABLE_PLOTTING"] = True
  #Meta data
  if metadata_only_flag:
    GLOBALS_DICT["METADATA_ONLY"] = True

  #########################
  ##3. Make output object##
  #########################
  with h5py.File(input_filename, "r") as inp_file:
    img_xs = inp_file["image_metadata"]["x"][start_frame_num:end_frame_num]
    img_ys = inp_file["image_metadata"]["y"][start_frame_num:end_frame_num]
    img_zs = inp_file["image_metadata"]["z"][start_frame_num:end_frame_num]
    img_frameNum = np.arange(start_frame_num,end_frame_num)
    nRows,nCols = inp_file["data"].shape[1:]

  frame_info = {}
  for i, frameNum in enumerate(img_frameNum):
    frame_info[frameNum] = {"frameNum":frameNum,"img_x": img_xs[i],"img_y": img_ys[i],"img_z": img_zs[i],"coords": [],"labels": [],
                            "baseline_estimate":-1,"residual_stdev_estimate":-1,"n_hot_pixels":-1}

  ##################################################################
  ##4. Generate a list of arguments to pass to our cluster finder.##
  ##################################################################
  #If we are stacking, then this is a list of lists of frames for each stack
  if stack_frames_flag:
    frame_inputs = img_utils.GetUniqueStacks(frame_info)
  else:
    frame_inputs = list(img_frameNum)     

  ##############
  ##5. Cluster##
  ##############
  #Single-threaded call
  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    for frame_input in tqdm.tqdm(frame_inputs):
      resultsDict = findClusters(frame_input)
      #for stacked images
      if isinstance(frame_input,list):
        for frameNum in frame_input:
          frame_info[frameNum]["coords"] = resultsDict["coords"].copy()
          frame_info[frameNum]["labels"] = resultsDict["labels"].copy()
      #For single frames
      else:
        frameNum = frame_input
        frame_info[frameNum]["coords"] = resultsDict["coords"].copy()
        frame_info[frameNum]["labels"] = resultsDict["labels"].copy()
        frame_info[frameNum]["baseline_estimate"] = resultsDict["baseline_estimate"]
        frame_info[frameNum]["residual_stdev_estimate"] = resultsDict["residual_stdev_estimate"]
        frame_info[frameNum]["n_hot_pixels"] = resultsDict["n_hot_pixels"]
  #Multi-threaded call
  else:
    with mp.Pool(initializer=init_worker, initargs=(GLOBALS_DICT,)) as pool:
      for resultsDict in tqdm.tqdm(pool.imap(find2DClusters,frame_inputs),total=len(frame_inputs)):
        frame_input = resultsDict["frameNum"]
        #For stacked images
        if isinstance(frame_input,list):
          for frameNum in frame_input:
            frame_info[frameNum]["coords"] = resultsDict["coords"].copy()
            frame_info[frameNum]["labels"] = resultsDict["labels"].copy()
        #For single frames
        else:
          frameNum = frame_input
          frame_info[frameNum]["coords"] = resultsDict["coords"].copy()
          frame_info[frameNum]["labels"] = resultsDict["labels"].copy()
          frame_info[frameNum]["baseline_estimate"] = resultsDict["baseline_estimate"]
          frame_info[frameNum]["residual_stdev_estimate"] = resultsDict["residual_stdev_estimate"]
          frame_info[frameNum]["n_hot_pixels"] = resultsDict["n_hot_pixels"]

  ###################################################
  ##6. For non-stacked
  #Only if we are not stacking
  if not stack_frames_flag:
    frame_info = img_utils.FilterSingleFrameClusters(frame_info,nRows,nCols)

  #Dilate clusters so we get pixels from the neighboring slice

  #########################
  ##7. Integrate clusters##
  #########################
  if not GLOBALS_DICT["METADATA_ONLY"]:
    integration_inputs = list(frame_info.values())

    #Single-threaded call
    if GLOBALS_DICT["ENABLE_PLOTTING"]:
      for frame_input in tqdm.tqdm(integration_inputs):
        resultsDict = integrateClusters(frame_input)
        frameNum = resultsDict["frameNum"]
        frame_info[frameNum] = resultsDict

    #Multi-threaded call
    else:
      with mp.Pool(initializer=init_worker,initargs=(GLOBALS_DICT,)) as pool:
        for resultsDict in tqdm.tqdm(pool.imap(integrateClusters,integration_inputs),
                                    total=len(integration_inputs)):
          frameNum = resultsDict["frameNum"]
          frame_info[frameNum] = resultsDict

  ####################
  ##8. Write to file##
  ####################
  #io_utils.WriteToFile(output_filename,frame_info)