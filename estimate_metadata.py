import sys
import h5py
import numpy as np
from astropy.stats import mad_std
from utils import io_utils, img_utils

inpFilename = sys.argv[1]
outFilename = sys.argv[2]
downsample = 4
pixel_size_um = 0.92

with h5py.File(inpFilename,"r") as inp_file:
  data = inp_file["data"]
  img_xs = inp_file["image_metadata"]["x"]
  img_ys = inp_file["image_metadata"]["y"]
  img_zs = inp_file["image_metadata"]["z"]
  pixel_size_um = inp_file["image_metadata"]["pixelsize_x"] #todo - if we have different x and y pixel sizes, we need to restructure this code

  frame_info = {}
  for frameNum in range(data.shape[0]):
    if frameNum%10==0:
      print(f"On frame {frameNum} of {data.shape[0]}")
    img = data[frameNum][::downsample,::downsample]
    frame_info[frameNum] = img_utils.Frame(frameNum,img_xs[frameNum],img_ys[frameNum],img_zs[frameNum],data.shape[1],data.shape[2],pixel_size_um[frameNum])
    frame_info[frameNum].baseline_estimate = np.median(img)
    frame_info[frameNum].residual_stdev_estimate = mad_std(img,ignore_nan=True)
    
  pixels,images = io_utils.build_output_columns(frame_info)
  io_utils.write_to_file(outFilename,pixels,images)