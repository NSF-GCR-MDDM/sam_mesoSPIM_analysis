"""
Scan the hysteresis low threshold on a block of frames, with the high threshold fixed at the config value. The low threshold
sets how far clusters grow from their seeds. For each low threshold, track:
  - clusters per frame: drops when lowering the threshold merges neighboring clusters
  - pixels per cluster: how far clusters grow
  - pixels per noise cluster: clusters found the same way on the negative of the image are noise only, so their size is how
    far pure noise grows from a seed at this low threshold
Pick the low threshold where clusters have mostly stopped growing, before merging and noise growth take off.

Example:
python low_threshold_scan.py data/file.h5 --darkFile data/dark.h5 --config config/QDots_10x.jsonc --startFrame 1000 --endFrame 1050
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
from utils import img_utils, io_utils

#Lowest low threshold to scan and step, in sigma. The scan runs up to the config's high threshold
LOW_SIGMA_MIN = 1.0
LOW_SIGMA_STEP = 0.25


def get_low_sigmas(config):
  return np.arange(LOW_SIGMA_MIN,config["hysteresis_high_sigma"]+1e-6,LOW_SIGMA_STEP)


def count_clusters_vs_low_threshold(img):
  #Same steps as img_utils.find_clusters up to the threshold, then threshold and cluster per low threshold on the image and its negative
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

  #Threshold and cluster for each low threshold, on the image and on its negative. Counts and pixel totals only
  high = CONFIG["hysteresis_high_sigma"]*blurred_noise
  nClusters = []
  nPixels = []
  nNoiseClusters = []
  nNoisePixels = []
  for low_sigma in get_low_sigmas(CONFIG):
    low = low_sigma*blurred_noise

    threshold_mask = img_utils.compute_threshold_mask(img,low,high,CONFIG["hysteresis_min_seed_size"])
    __,n = ndimage.label(threshold_mask,structure=np.ones((3,3),dtype=bool))
    nClusters.append(n)
    nPixels.append(np.count_nonzero(threshold_mask))

    noise_mask = img_utils.compute_threshold_mask(-img,low,high,CONFIG["hysteresis_min_seed_size"])
    __,n = ndimage.label(noise_mask,structure=np.ones((3,3),dtype=bool))
    nNoiseClusters.append(n)
    nNoisePixels.append(np.count_nonzero(noise_mask))

  return nClusters,nPixels,nNoiseClusters,nNoisePixels


if __name__=="__main__":
  parser = argparse.ArgumentParser(description="Scan the hysteresis low threshold")
  parser.add_argument("input", help="HDF5 filename")
  parser.add_argument("--darkFile", type=str, default=None, help="Dark HDF5 filename")
  parser.add_argument("--config", type=str, default="config/default.jsonc", help="Config file")
  parser.add_argument("--startFrame", type=int, default=0, help="Frame to start on")
  parser.add_argument("--endFrame", type=int, default=50, help="Frame to end on")
  args = parser.parse_args()

  config = io_utils.load_config(args.config)
  low_sigmas = get_low_sigmas(config)
  print(f"High threshold fixed at {config['hysteresis_high_sigma']} sigma, scanning low threshold {low_sigmas[0]} to {low_sigmas[-1]}")

  #Dark frame, if requested
  dark_frame = None
  if args.darkFile is not None:
    with h5py.File(args.darkFile,"r") as dark_file:
      dark_frame = img_utils.combine_darks(dark_file["data"])

  GLOBALS_DICT = {"CONFIG":config,"DARK_FRAME":dark_frame}

  n_cpu = mp.cpu_count()-1
  if "n_cpu" in config:
    n_cpu = min(config["n_cpu"],mp.cpu_count())

  #Cluster each frame at every low threshold
  print("Finding clusters")
  inpFile = h5py.File(args.input,"r")
  endFrame = min(args.endFrame,inpFile["data"].shape[0])
  img_frameNum = np.arange(args.startFrame,endFrame)
  frames_to_process = (inpFile["data"][i] for i in img_frameNum)
  clusters = []
  pixels = []
  noise_clusters = []
  noise_pixels = []
  with mp.Pool(initializer=img_utils.init_worker,initargs=(GLOBALS_DICT,),processes=n_cpu) as pool:
    for nClusters,nPixels,nNoiseClusters,nNoisePixels in tqdm.tqdm(pool.imap(count_clusters_vs_low_threshold,frames_to_process),total=len(img_frameNum)):
      clusters.append(nClusters)
      pixels.append(nPixels)
      noise_clusters.append(nNoiseClusters)
      noise_pixels.append(nNoisePixels)
  inpFile.close()

  #Totals over frames, for each low threshold
  total_clusters = np.sum(clusters,axis=0)
  total_pixels = np.sum(pixels,axis=0)
  total_noise_clusters = np.sum(noise_clusters,axis=0)
  total_noise_pixels = np.sum(noise_pixels,axis=0)

  nFrames = len(img_frameNum)
  clusters_per_frame = total_clusters/nFrames
  pixels_per_cluster = total_pixels/np.clip(total_clusters,1,None)
  pixels_per_noise_cluster = np.where(total_noise_clusters>0,total_noise_pixels/np.clip(total_noise_clusters,1,None),np.nan)

  #Table
  print("low_sigma  clusters/frame  pixels/cluster  noise_clusters  pixels/noise_cluster")
  for ilow,low_sigma in enumerate(low_sigmas):
    print(f"{low_sigma:9.2f}  {clusters_per_frame[ilow]:14.1f}  {pixels_per_cluster[ilow]:14.1f}  {total_noise_clusters[ilow]:14d}  {pixels_per_noise_cluster[ilow]:20.1f}")

  #Plots, in a folder named after the data set. File names say which scan, the high threshold used, and whether a dark was used
  dataset_name = os.path.splitext(os.path.basename(args.input))[0]
  out_dir = os.path.join("threshold_scans",dataset_name)
  os.makedirs(out_dir,exist_ok=True)
  dark_tag = "dark" if args.darkFile is not None else "nodark"
  out_prefix = os.path.join(out_dir,f"low_scan_high{config['hysteresis_high_sigma']}_{dark_tag}")

  fig,ax = plt.subplots()
  ax.plot(low_sigmas,clusters_per_frame,"o-")
  ax.set_xlabel("Hysteresis low threshold [sigma]")
  ax.set_ylabel("Clusters per frame")
  fig.savefig(f"{out_prefix}_clusters.png")

  fig,ax = plt.subplots()
  ax.plot(low_sigmas,pixels_per_cluster,"o-")
  ax.set_xlabel("Hysteresis low threshold [sigma]")
  ax.set_ylabel("Pixels per cluster")
  fig.savefig(f"{out_prefix}_pixels_per_cluster.png")

  fig,ax = plt.subplots()
  ax.plot(low_sigmas,pixels_per_noise_cluster,"o-")
  ax.set_xlabel("Hysteresis low threshold [sigma]")
  ax.set_ylabel("Pixels per noise cluster")
  fig.savefig(f"{out_prefix}_pixels_per_noise_cluster.png")

  print(f"Saved plots to {out_dir}")
  plt.show()