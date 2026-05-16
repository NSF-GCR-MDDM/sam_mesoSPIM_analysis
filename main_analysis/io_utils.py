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
  parser.add_argument('--ENABLE_PLOTTING', action='store_true')
  parser.add_argument('--METADATA_ONLY', action='store_true')
  parser.add_argument("--STACK_FRAME_NUMBERS",type=int,nargs=2,metavar=("START", "END"),default=None,help="Frame range for stacked-frame analysis: START inclusive, END exclusive")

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

  #Enable plotting flag
  enable_plotting=False
  if args.ENABLE_PLOTTING:
    enable_plotting = True
  #Do metadata analysis only flag
  metadata_only = False
  if args.METADATA_ONLY:
    metadata_only = True
  
  #User will supply start and end frames numbers, image will be stacked and analysis will be run, then
  #all images will be processed using those coords
  if args.STACK_FRAME_NUMBERS is not None:
    stack_start_frame = args.STACK_FRAME_NUMBERS[0]
    stack_end_frame = args.STACK_FRAME_NUMBERS[1]

    if stack_start_frame < 0:
      stack_start_frame = 0
    if stack_end_frame==-1 or stack_end_frame>nImages:
      stack_end_frame = nImages
    if stack_end_frame <= stack_start_frame:
      print(f"Error! Start frame is >= end frame")
      sys.exit()
  else:
    stack_start_frame = None
    stack_end_frame = None

  return {"input_filename":args.input,
          "output_filename":args.output,
          "dark_filename":args.darkFile,
          "start_frame_num":startFrame,
          "end_frame_num":endFrame,
          "config_args":config,
          "enable_plotting_flag":enable_plotting,
          "metadata_only_flag":metadata_only,
          "stacked_frame_range":[stack_start_frame,stack_end_frame]
          }

def WriteToFile(inp_filename,out_filename,results,startFrame,endFrame):

  #Load meta data - x,y,z coords of images
  with h5py.File(inp_filename, "r") as inp_file:
    meta_x = inp_file["image_metadata"]["x"][startFrame:endFrame]
    meta_y = inp_file["image_metadata"]["y"][startFrame:endFrame]
    meta_z = inp_file["image_metadata"]["z"][startFrame:endFrame]

  #Write output pixels in flat tree of label,x,y,z,intensity,frameNum
  all_labels = []
  all_x = []
  all_y = []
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
    for i, _ in enumerate(range(startFrame, endFrame)):
      labels, coords, pix_intensities, hot_pixels, baseline, baseline_std, frameNum = results[i]

      rows = coords[:,0]
      cols = coords[:,1]

      all_labels.append(labels)
      all_x.append(cols)
      all_y.append(rows)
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
      all_labels = np.concatenate(all_labels)
      all_intensities = np.concatenate(all_intensities)
      all_frameNums = np.concatenate(all_frameNums)
    else:
      all_x = np.array([])
      all_y = np.array([])
      all_intensities = np.array([])
      all_labels = np.array([])
      all_frameNums = np.array([])

    out_file.create_dataset("pix_frameNum", data=np.array(all_frameNums))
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