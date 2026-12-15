import sys
import h5py
import uproot as up
import matplotlib.pyplot as plt

if not len(sys.argv)==2:
  print("Error! Usage is python plot_metadata.py <inpFile>, where input is a .root or .h5 file, exiting!")
  sys.exit()
inpFilename = sys.argv[1]

#Load
if inpFilename.endswith(".h5"):
  with h5py.File(inpFilename,"r") as inp_file:
    frameNums = inp_file["img_frameNum"][:]
    baselines = inp_file["img_baseline"][:]
    baseline_devs = inp_file["img_baseline_dev"][:]
    n_hot_pixels = inp_file["img_nHotPixels"][:]
elif inpFilename.endswith(".root"):
  with up.open(inpFilename) as inp_file:
    image_tree = inp_file["images"]
    frameNums = image_tree["img_frameNum"].array(library="np")
    baselines = image_tree["img_baseline"].array(library="np")
    baseline_devs = image_tree["img_baseline_dev"].array(library="np")
    n_hot_pixels = image_tree["img_nHotPixels"].array(library="np")
else:
  print("Error! Input file must end in .root or .h5, exiting!")
  sys.exit()

#Plot
fig,axs = plt.subplots(3,1,figsize=(12,10),sharex=True)
axs[0].plot(frameNums,baselines,".-")
axs[0].set_ylabel("Baseline")
axs[0].grid()
axs[1].plot(frameNums,baseline_devs,".-")
axs[1].set_ylabel("Baseline dev")
axs[1].grid()
axs[2].plot(frameNums,n_hot_pixels,".-")
axs[2].set_ylabel("Hot pixels")
axs[2].set_xlabel("Frame number")
axs[2].grid()
fig.suptitle(inpFilename)
plt.tight_layout()
plt.show()