import sys
import h5py
import numpy as np
import multiprocessing as mp
import tqdm
from astropy.stats import mad_std
from utils import io_utils, img_utils

downsample = 4
camera_offset_adc = 200 #Nominal offset, no dark used here

def init_worker(filename):
  global inp_data
  inp_data = h5py.File(filename,"r")["data"]

def process_frame(frameNum):
  full_img = inp_data[frameNum]
  img = full_img[::downsample,::downsample]
  __,n_hot_pixels,__ = img_utils.clean_hot_pixels_median_spike(full_img.astype(np.float32),offset=camera_offset_adc)
  return frameNum,np.median(img),mad_std(img,ignore_nan=True),n_hot_pixels

if __name__=="__main__":
  inpFilename = sys.argv[1]
  outFilename = sys.argv[2]
  if outFilename.endswith(".h5"):
    print("Error! Only root output supported")
    sys.exit()
    
  n_cpu = int(sys.argv[3]) if len(sys.argv)>3 else mp.cpu_count()-1

  with h5py.File(inpFilename,"r") as inp_file:
    nFrames,nRows,nCols = inp_file["data"].shape
    img_xs = inp_file["image_metadata"]["x"][:]
    img_ys = inp_file["image_metadata"]["y"][:]
    img_zs = inp_file["image_metadata"]["z"][:]
    pixel_size_um = inp_file["image_metadata"]["pixelsize_x"][:] #todo - if we have different x and y pixel sizes, we need to restructure this code

  frame_info = {}
  for frameNum in range(nFrames):
    frame_info[frameNum] = img_utils.Frame(frameNum,img_xs[frameNum],img_ys[frameNum],img_zs[frameNum],nRows,nCols,pixel_size_um[frameNum])

  with mp.Pool(processes=n_cpu,initializer=init_worker,initargs=(inpFilename,)) as pool:
    for frameNum,baseline,dev,n_hot_pixels in tqdm.tqdm(pool.imap_unordered(process_frame,range(nFrames),chunksize=8),total=nFrames):
      frame_info[frameNum].baseline_estimate = baseline
      frame_info[frameNum].residual_stdev_estimate = dev
      frame_info[frameNum].n_hot_pixels = n_hot_pixels

  pixels,images = io_utils.build_output_columns(frame_info)
  io_utils.write_to_file(outFilename,pixels,images)