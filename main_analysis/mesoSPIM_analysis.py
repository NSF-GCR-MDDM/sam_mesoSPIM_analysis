#Generic script for analyzing mesospim data
import multiprocessing as mp
import io_utils
import numpy as np
import tqdm
import h5py
import matplotlib.pyplot as plt
from astropy.stats import mad_std
from scipy import ndimage
from skimage import morphology
import img_utils, plotting_utils

#Globals used in multiprocessing calls
INP_FILENAME = None
DARK_FRAME = None
ENABLE_PLOTTING = False

#Load globals when initializing a threaded worker
def init_worker(inp_filename,dark_frame):
  global INP_FILENAME,DARK_FRAME
  DARK_FRAME = dark_frame
  INP_FILENAME = inp_filename

#Main analysis routine
def processImage(frameNum):
  ##pen file
  with h5py.File(INP_FILENAME, "r") as f:

    #1. Get light frame
    img = f["data"][frameNum].astype(np.float32)
    if ENABLE_PLOTTING:
      raw_image = img.copy()

    #2. Subtract dark, if possible
    if DARK_FRAME is not None:
      img -= DARK_FRAME
    if ENABLE_PLOTTING:
      dark_sub_image = img.copy()

    #3. Remove hot pixels
    img,hot_pixels = img_utils.removeHotPixels_medianSpike(img)
    if ENABLE_PLOTTING:
      hot_pix_cor_image = img.copy()

    #4. Estimate background using median + gaussian filter, subtract from img. Estimate background level
    bgnd = img_utils.estimateBackground(img)
    img -= bgnd
    if ENABLE_PLOTTING:
      bgnd_sub_image = img.copy()

    baseline_estimate = np.nanmedian(bgnd)
    baseline_std_estimate = mad_std(bgnd, ignore_nan=True)

    #5. Find signal pixels - we're using hysteresis thresholding now, but aren't sure if this is optimal
    low_sigma=0.1
    high_sigma=1.5
    min_seed_size = 6

    noise = mad_std(img, ignore_nan=True)
    low = low_sigma * noise
    high = high_sigma * noise

    threshold_mask = img_utils.computeThresholdMask(img,low,high,min_seed_size)

    #6. DBSCAN clustering to bridge non-contiguous track pixels
    coords,labels = img_utils.getClustersDBSCAN(threshold_mask)
    coords,labels = img_utils.dilateClusters(coords,labels)

    #7. Mask signal regions
    background_mask = np.full(img.shape, True, dtype=bool)
    for row, col in coords:
      background_mask[row, col] = False

    #8. Blur bgnd, interpolate bgnd under pixels
    interp_bgnd_frame = img_utils.interpolateBgnds(img,background_mask)
    
    #9. Calculate background structure/noise
    #baseline = np.nanmedian(interp_bgnd_frame[background_mask])
    #baseline_std = mad_std(interp_bgnd_frame[background_mask], ignore_nan=True)

    #10. subtract and integrate cluster pixels
    img -= interp_bgnd_frame
    pixel_brightnesses = img[coords[:,0], coords[:,1]]

    #12. Cut out signals based on intensity to avoid later clustering on garbage TODO
    #Set cluster integrated cluster requirement of 750 
    #kept_coords,kept_labels = img_utils.filterClustersByThreshold(coords,labels,img,threshold=1000)

    if ENABLE_PLOTTING:
      print(baseline_estimate,baseline_std_estimate)
      #plotting_utils.plotClusterBrightnessHistogram(coords, labels, img, bins=100, log=False)
      plotting_utils.showPlots(frameNum,raw=raw_image,dark_sub=dark_sub_image,hot_pixel_corr=hot_pix_cor_image,bgnd=bgnd,bgnd_sub_image=bgnd_sub_image,
                               threshold_mask=threshold_mask,coords=coords,labels=labels,background_mask=background_mask,interp_bgnd_frame=interp_bgnd_frame)
  
  return coords, pixel_brightnesses, hot_pixels, baseline_estimate, baseline_std_estimate

if __name__=="__main__":
  #Parse arguments
  nImages,INP_FILENAME,out_filename,dark_filename,startFrame,endFrame = io_utils.parseArgs()
  
  #0. Generate dark
  if dark_filename is not None:
    dark_file = h5py.File(dark_filename,"r")
    darks = dark_file["data"]
    DARK_FRAME = img_utils.combineDarks(darks)
    dark_file.close()

  if ENABLE_PLOTTING: 
    #Sequential plotting for debugging
    results = []
    for frameNum in tqdm.tqdm(range(startFrame, endFrame)):
      results.append(processImage(frameNum))
  else:
    #Multiprocessing loop
    with mp.Pool(initializer=init_worker, initargs=(INP_FILENAME, DARK_FRAME)) as pool:
      results = list(tqdm.tqdm(pool.imap(processImage, range(startFrame,endFrame)), total=(endFrame-startFrame)))

  #Load meta data - really just x,y,z
  with h5py.File(INP_FILENAME, "r") as inp_file:
    meta_x = inp_file["image_metadata"]["x"][startFrame:endFrame]
    meta_y = inp_file["image_metadata"]["y"][startFrame:endFrame]
    meta_z = inp_file["image_metadata"]["z"][startFrame:endFrame]

  #13. Write output pixels in flat tree, x,y,z,brightness
  all_x = []
  all_y = []
  all_z = []
  all_brightness = []
  hot_pixel_counts = []
  baselines = []
  baseline_devs = []
  zs = []

  with h5py.File(out_filename, "w") as out_file:
    hot_group = out_file.create_group("hot_pixels")

    for i, frameNum in enumerate(range(startFrame, endFrame)):
      coords, pixel_brightnesses, hot_pixels, baseline, baseline_std = results[i]

      rows = coords[:,0]
      cols = coords[:,1]

      # image coords: row=y, col=x
      all_x.append(cols + meta_x[i])
      all_y.append(rows + meta_y[i])
      all_z.append(np.full(len(coords), meta_z[i]))
      all_brightness.append(pixel_brightnesses)

      hot_pixel_counts.append(len(hot_pixels))
      baselines.append(baseline)
      baseline_devs.append(baseline_std)
      zs.append(meta_z[i])

    if len(all_x) > 0:
      all_x = np.concatenate(all_x)
      all_y = np.concatenate(all_y)
      all_z = np.concatenate(all_z)
      all_brightness = np.concatenate(all_brightness)
    else:
      all_x = np.array([])
      all_y = np.array([])
      all_z = np.array([])
      all_brightness = np.array([])

    out_file.create_dataset("x", data=all_x)
    out_file.create_dataset("y", data=all_y)
    out_file.create_dataset("z", data=all_z)
    out_file.create_dataset("brightness", data=all_brightness)

    out_file.create_dataset("hot_pixel_counts", data=np.array(hot_pixel_counts))
    out_file.create_dataset("baselines", data=np.array(baselines))
    out_file.create_dataset("baseline_devs", data=np.array(baseline_devs))
    out_file.create_dataset("frame_z", data=np.array(zs))
