"""
Analyze mesoSPIM image stacks and extract candidate fluorescence tracks.

The pipeline identifies candidate signal pixels independently in each 2D
image, removes clusters that do not have supporting pixels in neighboring
z slices, integrates the surviving pixels, and writes the resulting
zero-suppressed data and image metadata to an output file.

Pipeline
--------
1. Read image metadata and initialize a Frame object for each image.

2. Find 2D clusters with ``find_clusters``:
   - Dark-frame subtraction.
   - Hot-pixel correction.
   - Background estimation and subtraction.
   - Hysteresis thresholding.
   - Threshold-mask dilation.
   - Connected-component labeling.

3. Remove single-slice clusters with ``filter_single_frame_clusters``:
   - Group frames by (img_x, img_y).
   - Sort each image stack by img_z.
   - Remove 2D clusters with no overlapping pixels in either neighboring
     z slice.

4. Integrate surviving clusters with ``integrate_clusters``:
   - Reload the original image.
   - Apply dark subtraction and hot-pixel correction.
   - Mask surviving signal pixels.
   - Interpolate the background beneath signal regions.
   - Subtract the interpolated background.
   - Store the brightness of each surviving pixel.
   
5. Calculate 2D cluster quantities
   - Integrated brightness
   - Peak brightness
   - 2D track length
   
6. Write the processed data to the output file.

Notes
-----
Images may optionally be averaged over z before 2D cluster finding. In this
mode, neighboring-slice filtering is not applied.

Three-dimensional cluster reconstruction, z dilation, and PSF deconvolution
are not performed by this pipeline. The output retains the 2D clusters in
each image slice for possible downstream 3D processing.

Remaining Work
--------------
- Print out 1D hists of track length, brightness, integral of clusters along with 2D histograms, for quick debugging
- Add an option to save clusters rejected by neighboring-slice filtering.
- Add comprehensive validation of configuration parameters and incompatible command-line options.
- Investigate optional single-slice z dilation for downstream PSF deconvolution.

Separate Analysis
-----------------
- 3D clustering and PSF deconvolution.
- Interactive 3D cluster visualization.
- Image registration.
"""
import multiprocessing as mp
import numpy as np
import tqdm
import h5py
from astropy.stats import mad_std
from scipy import ndimage
from utils import img_utils, io_utils
from scipy.ndimage import gaussian_filter
import os

if __name__=="__main__":
  ######################
  ##0. Parse arguments##
  ######################
  args = io_utils.parse_args()

  ########################################
  ##1. Generate dark frame, if requested##
  ########################################
  dark_frame = None
  if args["dark_filename"] is not None:
    with h5py.File(args["dark_filename"],"r") as dark_file:
      dark_frame = img_utils.combine_darks(dark_file["data"])

  ##########################
  ##2. Set flags & globals##
  ##########################
  GLOBALS_DICT = {"CONFIG":args["config_args"],
                  "DARK_FRAME":dark_frame,
                  "METADATA_ONLY":args["metadata_only_flag"],
                  "PLOT_CLUSTERS":args["plot_clusters_flag"],
                  "PLOT_INTEGRALS":args["plot_integrals_flag"],
                  "INPUT_FILENAME":args["input_filename"]}

  import multiprocessing
  if "n_cpu" in args["config_args"]:
    n_cpu = args["config_args"]["n_cpu"]
    if n_cpu>multiprocessing.cpu_count():
      n_cpu = multiprocessing.cpu_count()
  else:
    n_cpu = multiprocessing.cpu_count()-1

  #########################
  ##3. Make output object##
  #########################
  with h5py.File(args["input_filename"], "r") as inp_file:
    img_xs = inp_file["image_metadata"]["x"][args["start_frame_num"]:args["end_frame_num"]]
    img_ys = inp_file["image_metadata"]["y"][args["start_frame_num"]:args["end_frame_num"]]
    img_zs = inp_file["image_metadata"]["z"][args["start_frame_num"]:args["end_frame_num"]]
    pixel_sizes_um = inp_file["image_metadata"]["pixelsize_x"][args["start_frame_num"]:args["end_frame_num"]]
    img_frameNum = np.arange(args["start_frame_num"],args["end_frame_num"])
    nRows,nCols = inp_file["data"].shape[1:]

  frame_info = {}
  for i, frameNum in enumerate(img_frameNum):
    frame_info[frameNum] = img_utils.Frame(frameNum,img_xs[i],img_ys[i],img_zs[i],nRows,nCols,pixel_sizes_um[i])

  ##################################################################
  ##4. Generate a list of arguments to pass to our cluster finder.##
  ##################################################################
  #If we are stacking, then this is a list of lists of frames for each stack
  if args["stack_frames_flag"]:
    #Returns a dict of frame numbers belonging to each stack indexed by (img_x, img_y)
    stacked_frame_dict = img_utils.get_unique_stack_frame_nums(frame_info)
    frames_to_process = []
    stacked_frame_nums = []
    for frame_nums in stacked_frame_dict.values():
      frames_to_process.append(img_utils.gen_image_stacks(args["input_filename"],frame_nums)) 
      stacked_frame_nums.append(frame_nums)
  else:
    #Lazy-loading
    inpFile = h5py.File(args["input_filename"],"r")
    frames_to_process = (inpFile["data"][i] for i in img_frameNum)

  ####################
  ##5. Find clusters##
  ####################
  #Single-threaded call
  print("Finding clusters")
  if GLOBALS_DICT["PLOT_CLUSTERS"]:
    img_utils.init_worker(GLOBALS_DICT)

    for iframe,frame in enumerate(tqdm.tqdm(frames_to_process)):
      clustersDict = img_utils.find_clusters(frame)

      #for stacked images
      if args["stack_frames_flag"]:
        for frameNum in stacked_frame_nums[iframe]:
          frame_info[frameNum].coords = clustersDict["coords"]
          frame_info[frameNum].labels = clustersDict["labels"]
      #For single frames
      else:
        frameNum = img_frameNum[iframe]
        frame_info[frameNum].coords = clustersDict["coords"]
        frame_info[frameNum].labels = clustersDict["labels"]
        frame_info[frameNum].baseline_estimate = clustersDict["baseline_estimate"]
        frame_info[frameNum].residual_stdev_estimate = clustersDict["residual_stdev_estimate"]
        frame_info[frameNum].n_hot_pixels = clustersDict["n_hot_pixels"]

  #Multi-threaded call
  else:
    with mp.Pool(initializer=img_utils.init_worker, initargs=(GLOBALS_DICT,),processes=n_cpu) as pool:
      nFramesToProcess = len(frames_to_process) if args["stack_frames_flag"] else len(img_xs)
      for iframe,clustersDict in enumerate(tqdm.tqdm(pool.imap(img_utils.find_clusters,frames_to_process),total=nFramesToProcess)):
        if args["stack_frames_flag"]==True:
          for frameNum in stacked_frame_nums[iframe]:
            frame_info[frameNum].coords = clustersDict["coords"]
            frame_info[frameNum].labels = clustersDict["labels"]
        else:
          frameNum = img_frameNum[iframe]
          frame_info[frameNum].coords = clustersDict["coords"]
          frame_info[frameNum].labels = clustersDict["labels"]
          frame_info[frameNum].baseline_estimate = clustersDict["baseline_estimate"]
          frame_info[frameNum].residual_stdev_estimate = clustersDict["residual_stdev_estimate"]
          frame_info[frameNum].n_hot_pixels = clustersDict["n_hot_pixels"]

  #Close input file - we will re-open for integrating
  if not args["stack_frames_flag"]:
    inpFile.close()

  ############################################################
  ##6. Filter out clusters that exist only in a single frame##
  ############################################################
  #Ignored if we found clusters on stacked images
  if not args["stack_frames_flag"] and not args["metadata_only_flag"] and not args["disable_neighbor_filtering"]:
    frame_info = img_utils.filter_single_frame_clusters(frame_info,nRows,nCols)

  ##############################################################
  ##7. Merge nearby clusters in neighboring frames into hulls##
  ##############################################################
  #Ignored if we found clusters on stacked images, or if bridge_max_distance_px is 0. Must run after the neighbor filter.
  if not args["stack_frames_flag"] and not args["metadata_only_flag"] and GLOBALS_DICT["CONFIG"]["bridge_max_distance_px"]>0:
    frame_info = img_utils.bridge_neighboring_clusters(frame_info,nRows,nCols,max_distance_px=GLOBALS_DICT["CONFIG"]["bridge_max_distance_px"])
    
  #########################
  ##8. Integrate clusters##
  #########################
  if not GLOBALS_DICT["METADATA_ONLY"]:
    print("Integrating clusters")
    frames = list(frame_info.values())

    #Single-threaded call
    if GLOBALS_DICT["PLOT_INTEGRALS"]:
      img_utils.init_worker(GLOBALS_DICT)

      for frame in tqdm.tqdm(frames):
        resultsDict = img_utils.integrate_clusters(frame)
        frameNum = resultsDict["frameNum"]
        frame_info[frameNum].intensities = resultsDict["intensities"]
        frame_info[frameNum].baseline_estimate = resultsDict["baseline_estimate"]
        frame_info[frameNum].residual_stdev_estimate = resultsDict["residual_stdev_estimate"]
        frame_info[frameNum].n_hot_pixels = resultsDict["n_hot_pixels"]

    #Multi-threaded call
    else:
      with mp.Pool(initializer=img_utils.init_worker,initargs=(GLOBALS_DICT,),processes=n_cpu) as pool:
        for resultsDict in tqdm.tqdm(pool.imap(img_utils.integrate_clusters,frames),total=len(frames)):
          frameNum = resultsDict["frameNum"]
          frame_info[frameNum].intensities = resultsDict["intensities"]
          frame_info[frameNum].baseline_estimate = resultsDict["baseline_estimate"]
          frame_info[frameNum].residual_stdev_estimate = resultsDict["residual_stdev_estimate"]
          frame_info[frameNum].n_hot_pixels = resultsDict["n_hot_pixels"]


  ####################
  ##9. Write to file##
  ####################
  io_utils.write_to_file(args["output_filename"],frame_info)