"""
Scan the hysteresis high threshold on a block of frames. For each threshold, count the seeds per frame (connected regions above
the high threshold, after the minimum seed size cut) in the image and in its negative. After background subtraction the noise is
symmetric around zero and the signal is positive, so seeds in the negative image are noise only, and estimate the number of noise
seeds in the image. Seeds don't depend on the low threshold, so this scan is independent of it.

Example:
python high_threshold_scan.py data/file.h5 --darkFile data/dark.h5 --config config/QDots_10x.jsonc --startFrame 1000 --endFrame 1050
"""
import argparse
import os
import multiprocessing as mp
import numpy as np
import h5py
import tqdm
import matplotlib.pyplot as plt
from astropy.stats import mad_std
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from skimage import morphology
from utils import img_utils, io_utils

#High thresholds to scan, in sigma
HIGH_SIGMAS = np.arange(3.25,10.01,0.25)


def count_seeds_vs_threshold(img):
  #Same steps as img_utils.find_clusters up to the threshold, then count seeds on the image and its negative per high threshold
  img = img.astype(np.float32)
  CONFIG = img_utils.GLOBALS_DICT["CONFIG"]
  DARK_FRAME = img_utils.GLOBALS_DICT["DARK_FRAME"]

  #Subtract dark, if requested
  if DARK_FRAME is not None:
    img -= DARK_FRAME

  #Hot pixels
  offset = 0 if DARK_FRAME is not None else CONFIG["camera_offset_adc"]
  img,n_hot_pixels,hot_mask = img_utils.clean_hot_pixels_median_spike(img,nSigma=CONFIG["hotPixels_nSigma"],threshold=CONFIG["hotPixels_threshold"],offset=offset)

  #Background
  if CONFIG["bgnd_estimate_type"]=="median":
    bgnd = img_utils.estimate_background_median(img,median_filter_kernel=CONFIG["median_kernel_size"],gaussian_filter_sigma=CONFIG["median_blur_sigma"],downsample=CONFIG["median_downsample"])
  elif CONFIG["bgnd_estimate_type"]=="cma":
    bgnd = img_utils.estimate_background_CMA(img,halfwidth=CONFIG["cma_halfwidth"],reject_threshold=CONFIG["cma_reject_threshold"])
    bgnd = gaussian_filter(bgnd, sigma=CONFIG["cma_blur_sigma"])
  elif CONFIG["bgnd_estimate_type"]=="levelset":
    bgnd = img_utils.estimate_background_levelset(img,min_region_size=CONFIG["levelset_min_region_size"],smooth_sigma=CONFIG["levelset_smooth_sigma"])
  img -= bgnd
  residual_stdev_estimate = mad_std(img, ignore_nan=True)

  #Normalize residual by local noise
  bgnd_level = bgnd if DARK_FRAME is not None else bgnd - CONFIG["camera_offset_adc"]
  noise_map = np.sqrt(np.clip(bgnd_level,1,None))
  noise_map *= residual_stdev_estimate/np.median(noise_map)
  img /= noise_map

  #Blur and noise of the blurred image
  img = ndimage.gaussian_filter(img, sigma=CONFIG["hysteresis_pre_blur_sigma"])
  blurred_noise = mad_std(img, ignore_nan=True)

  #Seeds as in img_utils.compute_threshold_mask: pixels above the high threshold, regions smaller than the minimum seed size removed
  min_seed_size = CONFIG["hysteresis_min_seed_size"]
  nSeeds = []
  nNoiseSeeds = []
  for high_sigma in HIGH_SIGMAS:
    high = high_sigma*blurred_noise

    seed_mask = img > high
    noise_seed_mask = -img > high
    if min_seed_size > 1:
      seed_mask = morphology.remove_small_objects(seed_mask,max_size=min_seed_size - 1,connectivity=2)
      noise_seed_mask = morphology.remove_small_objects(noise_seed_mask,max_size=min_seed_size - 1,connectivity=2)

    __,n = ndimage.label(seed_mask,structure=np.ones((3,3),dtype=bool))
    nSeeds.append(n)
    __,n = ndimage.label(noise_seed_mask,structure=np.ones((3,3),dtype=bool))
    nNoiseSeeds.append(n)

  return nSeeds,nNoiseSeeds


if __name__=="__main__":
  parser = argparse.ArgumentParser(description="Scan the hysteresis high threshold")
  parser.add_argument("input", help="HDF5 filename")
  parser.add_argument("--darkFile", type=str, default=None, help="Dark HDF5 filename")
  parser.add_argument("--config", type=str, default="config/default.jsonc", help="Config file")
  parser.add_argument("--startFrame", type=int, default=0, help="Frame to start on")
  parser.add_argument("--endFrame", type=int, default=50, help="Frame to end on")
  args = parser.parse_args()

  config = io_utils.load_config(args.config)

  #Dark frame, if requested
  dark_frame = None
  if args.darkFile is not None:
    with h5py.File(args.darkFile,"r") as dark_file:
      dark_frame = img_utils.combine_darks(dark_file["data"])

  GLOBALS_DICT = {"CONFIG":config,"DARK_FRAME":dark_frame}

  n_cpu = mp.cpu_count()-1
  if "n_cpu" in config:
    n_cpu = min(config["n_cpu"],mp.cpu_count())

  #Count seeds in each frame at every threshold
  print("Counting seeds")
  inpFile = h5py.File(args.input,"r")
  endFrame = min(args.endFrame,inpFile["data"].shape[0])
  img_frameNum = np.arange(args.startFrame,endFrame)
  frames_to_process = (inpFile["data"][i] for i in img_frameNum)
  seeds = []
  noise_seeds = []
  with mp.Pool(initializer=img_utils.init_worker,initargs=(GLOBALS_DICT,),processes=n_cpu) as pool:
    for nSeeds,nNoiseSeeds in tqdm.tqdm(pool.imap(count_seeds_vs_threshold,frames_to_process),total=len(img_frameNum)):
      seeds.append(nSeeds)
      noise_seeds.append(nNoiseSeeds)
  inpFile.close()

  #Per frame, for each threshold
  seeds_per_frame = np.mean(seeds,axis=0)
  noise_seeds_per_frame = np.mean(noise_seeds,axis=0)
  noise_fraction = noise_seeds_per_frame/np.clip(seeds_per_frame,1e-9,None)

  #Table
  print("high_sigma  seeds/frame  noise_seeds/frame  noise_fraction")
  for isigma,high_sigma in enumerate(HIGH_SIGMAS):
    print(f"{high_sigma:10.2f}  {seeds_per_frame[isigma]:11.1f}  {noise_seeds_per_frame[isigma]:17.1f}  {noise_fraction[isigma]:14.4f}")

  #Plots, in a folder named after the data set. File names say which scan, and whether a dark was used
  dataset_name = os.path.splitext(os.path.basename(args.input))[0]
  out_dir = os.path.join("threshold_scans",dataset_name)
  os.makedirs(out_dir,exist_ok=True)
  dark_tag = "dark" if args.darkFile is not None else "nodark"
  out_prefix = os.path.join(out_dir,f"high_scan_{dark_tag}")

  fig,ax = plt.subplots()
  ax.plot(HIGH_SIGMAS,seeds_per_frame,"o-")
  ax.set_xlabel("Hysteresis high threshold [sigma]")
  ax.set_ylabel("Seeds per frame")
  fig.savefig(f"{out_prefix}_seeds.png")

  fig,ax = plt.subplots()
  ax.plot(HIGH_SIGMAS,noise_fraction,"o-")
  ax.set_xlabel("Hysteresis high threshold [sigma]")
  ax.set_ylabel("Noise seeds / seeds")
  fig.savefig(f"{out_prefix}_noise_fraction.png")

  print(f"Saved plots to {out_dir}")
  plt.show()