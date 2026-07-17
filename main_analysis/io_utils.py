import sys
import h5py
import argparse
import numpy as np
import json

def parseArgs():
  parser = argparse.ArgumentParser(description="General 2D analysis of mesoSPIM images")
  parser.add_argument("input", help="HDF5 filename")
  parser.add_argument("output", help="Output HDF5 filename")
  parser.add_argument("--darkFile", type=str, default=None, help="Dark HDF5 filename")
  parser.add_argument("--startFrame", type=int, default=0, help="Frame to start on")
  parser.add_argument("--endFrame", type=int, default=-1, help="Frame to end on")
  parser.add_argument("--config", type=str, default="config/default.jsonc", help="Config file")
  parser.add_argument('--ENABLE_PLOTTING', action='store_true', help="Runs processing in single-threaded mode, displaying output of various processing steps each slice")
  parser.add_argument('--METADATA_ONLY', action='store_true', help="Only does crude approximation of image parameters, helpful for selecting fiducial cuts")
  parser.add_argument('--STACK_FRAMES', action='store_true', help="Stack all frames per (x,y) pair to a single image, find coords from stacked img") 
  args = parser.parse_args()

  #Get light frames. Don't load into memory as the size can be large. Keep file handle
  inpFile = h5py.File(args.input, "r")
  if "data" not in inpFile:
    print("Error! No 'data' column in h5 file. Exiting!")
    sys.exit()
  images = inpFile["data"]
  nImages = images.shape[0]
  inpFile.close()

  #Get dark frame filename
  if args.darkFile is not None:
    darkFile = h5py.File(args.darkFile, "r")
    if "data" not in darkFile:
      print(f"Error! No 'data' column in dark h5 file {args.darkFile}")
      sys.exit()
    darkFile.close()

  #Handle user-supplied start and end frame numbers
  startFrame = args.startFrame
  if startFrame < 0:
    startFrame = 0

  endFrame = args.endFrame
  if endFrame > nImages or endFrame==-1:
    endFrame = nImages
  if endFrame < startFrame:
    endFrame = startFrame

  #Load config file
  with open(args.config, "r") as f:
    lines = f.readlines()
    lines = [line.split("//", 1)[0] for line in lines]  #drop comments
    text = "".join(lines)
    config = json.loads(text)

  #Check if background estimate type is valid
  if "bgnd_estimate_type" in config:
    if not config["bgnd_estimate_type"] in ["median","cma"]:
      print(f"Invalid background_estimate_type in config! Choices are 'median' or 'cma'. You put {config['bgnd_estimate_type']}")
      sys.exit()
  else:
    print(f"No background_estimate_type provided in config! Choices are 'median' or 'cma'")
    sys.exit()

  #Enable plotting flag
  enable_plotting=False
  if args.ENABLE_PLOTTING:
    enable_plotting = True
  #Do metadata analysis only flag
  metadata_only = False
  if args.METADATA_ONLY:
    metadata_only = True
  #Decide whether we are stacking all frames together for cluster finding
  stack_frames = False
  xy_pairs = {}
  if args.STACK_FRAMES:
    stack_frames = True
  
  return {"input_filename":args.input,
          "output_filename":args.output,
          "dark_filename":args.darkFile,
          "start_frame_num":startFrame,
          "end_frame_num":endFrame,
          "config_args":config,
          "enable_plotting_flag":enable_plotting,
          "metadata_only_flag":metadata_only,
          "stack_frames_flag":stack_frames
          }

def GetUniqueStacks(cluster_info):
  stacked_frame_dict = {}
  for frameNum,values in cluster_info.items():
    xy_tuple = (values["img_x"],values["img_y"])
    if not xy_tuple in stacked_frame_dict:
      stacked_frame_dict[xy_tuple] = [frameNum]
    else:
      stacked_frame_dict[xy_tuple].append(frameNum)
      
  print(f"Found {len(stacked_frame_dict)} unique (x,y) pairs to make into stacks. Unique stack coords are:")  
  for xy_tuple in stacked_frame_dict.keys():
    print(xy_tuple)

  frame_inputs = list(stacked_frame_dict.values())  #Each element is a list of frames
  return frame_inputs


def WriteToFile(inp_filename,out_filename,results,startFrame,endFrame):

  #Load meta data - x,y,z coordinates of images from image_metadata in input file
  with h5py.File(inp_filename, "r") as inp_file:
    meta_x = inp_file["image_metadata"]["x"][startFrame:endFrame]
    meta_y = inp_file["image_metadata"]["y"][startFrame:endFrame]
    meta_z = inp_file["image_metadata"]["z"][startFrame:endFrame]

  #Write output pixels to a flat tree
  all_labels = []
  all_x = [] #Pixel coordinates
  all_y = [] #Pixel coordinates
  all_img_x = [] #Image coordinatees
  all_img_y = [] #Image coordinates
  all_img_z = [] #Image_coordinates
  all_intensities = []
  all_frameNums = []

  #Quantities written out 1x per image, for debugging and sanity checks
  img_frameNums = []
  img_xs = []
  img_ys = []
  img_zs = []
  img_nHotPixels = []
  img_baselines = []
  img_baseline_devs = []

  with h5py.File(out_filename, "w") as out_file:
    for i,result in enumerate(results):
      labels = result["labels"]
      coords = result["coords"]
      pix_intensities = result["pix_intensities"]
      hot_pixels = result["hot_pixels"]
      baseline = result["baseline"]
      baseline_std = result["baseline_std"]
      frameNum = result["frameNum"]

      rows = coords[:,0]
      cols = coords[:,1]

      all_labels.append(labels)
      all_x.append(cols)
      all_y.append(rows)
      all_img_x.append(np.full(len(coords), meta_x[i]))
      all_img_y.append(np.full(len(coords), meta_y[i]))
      all_img_z.append(np.full(len(coords), meta_z[i]))
      all_intensities.append(pix_intensities)
      all_frameNums.append(np.full(len(coords), frameNum))

      img_frameNums.append(frameNum)
      img_nHotPixels.append(len(hot_pixels))
      img_baselines.append(baseline)
      img_baseline_devs.append(baseline_std)
      img_zs.append(meta_z[i])
      img_xs.append(meta_x[i])
      img_ys.append(meta_y[i])

    if len(all_x) > 0:
      all_x = np.concatenate(all_x)
      all_y = np.concatenate(all_y)
      all_img_x = np.concatenate(all_img_x)
      all_img_y = np.concatenate(all_img_y)
      all_img_z = np.concatenate(all_img_z)
      all_labels = np.concatenate(all_labels)
      all_intensities = np.concatenate(all_intensities)
      all_frameNums = np.concatenate(all_frameNums)
    else:
      all_x = np.array([])
      all_y = np.array([])
      all_img_x = np.array([])
      all_img_y = np.array([])
      all_img_z = np.array([])
      all_intensities = np.array([])
      all_labels = np.array([])
      all_frameNums = np.array([])

    out_file.create_dataset("pix_frameNum", data=np.array(all_frameNums))
    out_file.create_dataset("pix_img_x", data=all_img_x)
    out_file.create_dataset("pix_img_y", data=all_img_y)
    out_file.create_dataset("pix_img_z", data=all_img_z)
    out_file.create_dataset("pix_labels", data=all_labels)
    out_file.create_dataset("pix_x", data=all_x)
    out_file.create_dataset("pix_y", data=all_y)
    out_file.create_dataset("pix_intensity", data=all_intensities)

    out_file.create_dataset("img_frameNum", data=np.array(img_frameNums))
    out_file.create_dataset("img_nHotPixels", data=np.array(img_nHotPixels))
    out_file.create_dataset("img_baselines", data=np.array(img_baselines))
    out_file.create_dataset("img_baseline_devs", data=np.array(img_baseline_devs))
    out_file.create_dataset("img_z", data=np.array(img_zs))
    out_file.create_dataset("img_y", data=np.array(img_ys))
    out_file.create_dataset("img_x", data=np.array(img_xs)) 