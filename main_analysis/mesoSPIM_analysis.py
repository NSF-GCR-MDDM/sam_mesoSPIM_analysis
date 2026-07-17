#Generic script for analyzing mesospim data
import multiprocessing as mp
import numpy as np
import tqdm
import h5py
from astropy.stats import mad_std
from scipy import ndimage
import img_utils, plotting_utils, io_utils
from scipy.ndimage import gaussian_filter

#Globals used in multiprocessing calls
GLOBALS_DICT = None
def init_worker(globals_dict):
  global GLOBALS_DICT
  GLOBALS_DICT = globals_dict

########################################################################################
########################################################################################
########################################################################################

#Find clusters in image specified by frame number. If frameNumbers is more than one element, stack the frames and then use that to find clusters.
#Returns a dict containing the clustered pixels and labels for each frame, along with some metadata about the frame
def find2DClusters(frameNum):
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

  #Holds images at various states of processing
  plot_images = {"frameNum":frameNum,
                 "raw":None,"dark_and_hot_pix_corrected":None,
                 "bgnd_estimate":None,"bgnd_subtracted":None,"blurred":None,
                 "threshold_mask":None,"coords":None,"labels":None}
  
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
  ##4. Estimate background##
  ##########################
  #Two approaches being tested: Median filter, and 2D CMA filter
  #Median
  if CONFIG["bgnd_estimate_type"]=="median":
    bgnd = img_utils.estimateBackground(img,
                                        median_filter_kernel=CONFIG["median_kernel_size"],
                                        gaussian_filter_sigma=CONFIG["median_blur_sigma"],
                                        downsample=CONFIG["median_downsample"])
  elif CONFIG["bgnd_estimate_type"]=="cma":
    #CMA
    bgnd = img_utils.estimateBgndCMA(img,
                                     halfwidth=CONFIG["cma_halfwidth"],
                                     reject_threshold=CONFIG["cma_reject_thresh"])
    #We do this outside so we can accelerate the CMA filtering with numba
    bgnd = gaussian_filter(bgnd, sigma=CONFIG["cma_blur_sigma"])
  
  #Subtract the bgnd
  img -= bgnd

  #Estimate background level, standard deviation.
  baseline_estimate = np.nanmedian(bgnd)
  residual_stdev_estimate = mad_std(img, ignore_nan=True)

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
  blurred_noise = mad_std(img, ignore_nan=True)
  threshold_mask = img_utils.computeThresholdMask(img,
                                                  CONFIG["hysteresis_low_sigma"]*blurred_noise,
                                                  CONFIG["hysteresis_high_sigma"]*blurred_noise,
                                                  CONFIG["hysteresis_min_seed_size"])
  
  #Dilate threshold mask
  if CONFIG["threshold_mask_dilate_size"]>0:
    threshold_mask = ndimage.binary_dilation(threshold_mask,
                                           structure=np.ones((2*CONFIG["threshold_mask_dilate_size"]+1,2*CONFIG["threshold_mask_dilate_size"]+1),
                                           dtype=bool))

  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    plot_images["blurred"] = img.copy()
    plot_images["threshold_mask"] = threshold_mask

  ########################
  ##6. DBSCAN clustering##
  ########################
  #Cluster to join non-contiguous pixels into clusters
  coords,labels = img_utils.getClustersDBSCAN(threshold_mask,
                                              eps=CONFIG["DBSCAN_eps"],
                                              min_samples=CONFIG["DBSCAN_min_samples"])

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

#################
##MAIN FUNCTION##
#################
if __name__=="__main__":
  #Defaults
  GLOBALS_DICT = {
    "DARK_FRAME":None,
    "METADATA_ONLY": False,
    "ENABLE_PLOTTING": False,
    "CONFIG": None,
    "INPUT_FILENAME": None
  }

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

  cluster_info = {}
  for i, frameNum in enumerate(img_frameNum):
    cluster_info[frameNum] = {"img_x": img_xs[i],"img_y": img_ys[i],"img_z": img_zs[i],"coords": [],"labels": [],
                              "baseline_estimate":-1,"residual_stdev_estimate":-1,"n_hot_pixels":-1}

  ##################################################################
  ##4. Generate a list of arguments to pass to our cluster finder.##
  ##################################################################
  #If we are stacking, then this is a list of lists of frames for each stack
  if stack_frames_flag:
    frame_inputs = io_utils.GetUniqueStacks(cluster_info)
  else:
    frame_inputs = list(img_frameNum)     

  ##############
  ##5. Cluster##
  ##############
  #Single-threaded call
  if GLOBALS_DICT["ENABLE_PLOTTING"]:
    for frame_input in tqdm.tqdm(frame_inputs):
      resultsDict = find2DClusters(frame_input)
      #for stacked images
      if isinstance(frame_input,list):
        for frameNum in frame_input:
          cluster_info[frameNum]["coords"] = resultsDict["coords"].copy()
          cluster_info[frameNum]["labels"] = resultsDict["labels"].copy()
      #For single frames
      else:
        frameNum = frame_input
        cluster_info[frameNum]["coords"] = resultsDict["coords"].copy()
        cluster_info[frameNum]["labels"] = resultsDict["labels"].copy()
        cluster_info[frameNum]["baseline_estimate"] = resultsDict["baseline_estimate"]
        cluster_info[frameNum]["residual_stdev_estimate"] = resultsDict["residual_stdev_estimate"]
        cluster_info[frameNum]["n_hot_pixels"] = resultsDict["n_hot_pixels"]
  #Multi-threaded call
  else:
    with mp.Pool(initializer=init_worker, initargs=(GLOBALS_DICT,)) as pool:
      for resultsDict in tqdm.tqdm(pool.imap(find2DClusters,frame_inputs),total=len(frame_inputs)):
        frame_input = resultsDict["frameNum"]
        #For stacked images
        if isinstance(frame_input,list):
          for frameNum in frame_input:
            cluster_info[frameNum]["coords"] = resultsDict["coords"].copy()
            cluster_info[frameNum]["labels"] = resultsDict["labels"].copy()
        #For single frames
        else:
          frameNum = frame_input
          cluster_info[frameNum]["coords"] = resultsDict["coords"].copy()
          cluster_info[frameNum]["labels"] = resultsDict["labels"].copy()
          cluster_info[frameNum]["baseline_estimate"] = resultsDict["baseline_estimate"]
          cluster_info[frameNum]["residual_stdev_estimate"] = resultsDict["residual_stdev_estimate"]
          cluster_info[frameNum]["n_hot_pixels"] = resultsDict["n_hot_pixels"]

  ###################################################
  ##6. Ensure clusters exist in more than one frame##
  ###################################################
  #Only if we are not stacking
  if not stack_frames_flag:
    cluster_info = img_utils.crossFrameClusterCorrelation(cluster_info)

  #########################
  ##7. Integrate clusters##
  #########################
    #5. If not stacking        
    #io_utils.WriteToFile(input_filename,output_filename,results,start_frame_num,end_frame_num)