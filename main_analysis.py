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
from utils import img_utils, io_utils, cluster_3d_utils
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

  #####################################
  ##4. Assign stack numbers to frames##
  #####################################
  stacked_frame_dict = img_utils.assign_stacks(frame_info)

  ##################################################################
  ##5. Generate a list of arguments to pass to our cluster finder.##
  ##################################################################
  #If we are stacking, then this is a list of lists of frames for each stack
  if args["stack_frames_flag"]:
    stacked_frame_nums = list(stacked_frame_dict.values())
    frames_to_process = []
    for frame_nums in stacked_frame_nums:
      frames_to_process.append(img_utils.gen_image_stacks(args["input_filename"],frame_nums))
  else:
    #Lazy-loading
    inpFile = h5py.File(args["input_filename"],"r")
    frames_to_process = (inpFile["data"][i] for i in img_frameNum)

  ####################
  ##6. Find clusters##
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

  ######################################################################
  ##7. Link clusters in z, drop clusters not linked to any other frame##
  ######################################################################
  #Ignored if we found clusters on stacked images. Uses the z-closing distance, so blinking clusters within it are kept
  #0 or missing links adjacent frames only, the same as the old neighboring-frame filter
  z_closing_distance_um = GLOBALS_DICT["CONFIG"].get("z_closing_distance_um",0)
  if not args["stack_frames_flag"] and not args["metadata_only_flag"] and not args["disable_neighbor_filtering"]:
    frame_info = cluster_3d_utils.link_clusters_in_z(frame_info,stacked_frame_dict,z_closing_distance_um)

  #################
  ##8. Z-closing##
  #################
  #Fills gaps in z without extending clusters. Ignored for stacked images and metadata-only, or if z_closing_distance_um is 0 or missing
  #Runs on the raw clusters, before bridging and hulls
  if not args["stack_frames_flag"] and not args["metadata_only_flag"] and z_closing_distance_um>0:
    frame_info = cluster_3d_utils.close_clusters_in_z(frame_info,stacked_frame_dict,z_closing_distance_um)

  ################################################################
  ##9. Bridge nearby clusters in-plane, smooth with convex hulls##
  ################################################################
  #Must run after the neighbor filter. bridge_max_distance_px of 0 hulls each cluster individually
  if not args["metadata_only_flag"]:
    print("Bridging clusters")

    #Stacked mode: every frame in a stack has the same clusters, so bridge once per stack and copy to all its frames
    if args["stack_frames_flag"]:
      img_utils.init_worker(GLOBALS_DICT)
      for frame_nums in stacked_frame_dict.values():
        resultsDict = img_utils.bridge_clusters(frame_info[frame_nums[0]])
        for frameNum in frame_nums:
          frame_info[frameNum].coords = resultsDict["coords"]
          frame_info[frameNum].labels = resultsDict["labels"]

    #Otherwise each frame is bridged independently, in parallel
    else:
      frames = list(frame_info.values())
      with mp.Pool(initializer=img_utils.init_worker,initargs=(GLOBALS_DICT,),processes=n_cpu) as pool:
        for resultsDict in tqdm.tqdm(pool.imap(img_utils.bridge_clusters,frames),total=len(frames)):
          frameNum = resultsDict["frameNum"]
          frame_info[frameNum].coords = resultsDict["coords"]
          frame_info[frameNum].labels = resultsDict["labels"]

  ##################
  ##10. Z-dilation##
  ##################
  #Ignored if we found clusters on stacked images, or if z_dilation_setting is "off". Must run after the neighbor filter and bridging.
  if not args["stack_frames_flag"] and not args["metadata_only_flag"] and GLOBALS_DICT["CONFIG"]["z_dilation_setting"]!="off":
    #Distance is only needed in distance mode
    z_dilation_distance_um = 0
    if GLOBALS_DICT["CONFIG"]["z_dilation_setting"]=="distance":
      z_dilation_distance_um = GLOBALS_DICT["CONFIG"]["z_dilation_distance_um"]
    frame_info = cluster_3d_utils.dilate_clusters_in_z(frame_info,stacked_frame_dict,GLOBALS_DICT["CONFIG"]["z_dilation_setting"],z_dilation_distance_um)
    
  import os
  import resource
  print(f"Peak memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB")
  ##########################
  ##11. Integrate clusters##
  ##########################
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

  print(f"Peak memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB")
  ######################
  ##12. 3D clustering##
  ######################
  print("Preparing output")
  pixels,images = io_utils.build_output_columns(frame_info)
  del frame_info #Free up memory after forming output

  print(f"Peak memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB")

  #Skipped for metadata-only, where pix_label3D stays -1
  if not args["metadata_only_flag"]:
    print("Forming 3D clusters")
    #Stacked mode: every frame in a stack has identical clusters, so each stacked cluster is one 3D cluster
    if args["stack_frames_flag"]:
      pixels["pix_label3D"] = cluster_3d_utils.get_stacked_3d_clusters(pixels,stacked_frame_dict)
    else:
      pixels["pix_label3D"] = cluster_3d_utils.get_3d_clusters(pixels,images,stacked_frame_dict)
    print(f"Reduced {pixels['pix_label2D'].max()+1} 2D clusters to {pixels['pix_label3D'].max()+1} 3D clusters")

    print(f"Peak memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB")
    
    #Write pixels grouped by 3D cluster, in frame order within each cluster. Stable, so the existing frame order is kept
    order = np.argsort(pixels["pix_label3D"],kind="stable")
    for name in pixels:
      pixels[name] = pixels[name][order]  
    
    print(f"Peak memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB")

  ######################
  ##13. Write to file##
  ######################
  print("Writing output files")
  io_utils.write_to_file(args["output_filename"],pixels,images)