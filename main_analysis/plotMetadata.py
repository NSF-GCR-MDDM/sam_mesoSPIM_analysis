import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

inpFilename = sys.argv[1]

with h5py.File(inpFilename,"r") as inpFile:
  metaData_df = pd.DataFrame({
    "frameNum":inpFile["img_frameNum"][:],
    "nHotPixels":inpFile["img_nHotPixels"][:],
    "baselines":inpFile["img_baselines"][:],
    "baseline_devs":inpFile["img_baseline_devs"][:],
    "zs":inpFile["img_z"][:],
    "xs":inpFile["img_x"][:],
    "ys":inpFile["img_y"][:]
  })

exposure = 40.297
#exposure=6.125
#Plot z vs metadata - Num hot pixels, baseline, baseline rms
fig,ax = plt.subplots(1,3,figsize=(16,4))
ax[0].plot(metaData_df["frameNum"],metaData_df["nHotPixels"])
ax[0].set_xlabel("Frame Number")
ax[0].set_ylabel("# hot pixels")
ax[1].plot(metaData_df["frameNum"],metaData_df["baselines"]/exposure)
ax[1].set_xlabel("Frame Number")
ax[1].set_ylabel("Background (ADC)/sec.")
ax[1].set_xlim(350,2100)
ax[1].set_ylim(0,5)
ax[2].plot(metaData_df["frameNum"],metaData_df["baseline_devs"]/exposure)
ax[2].set_xlabel("Frame Number")
ax[2].set_ylabel("Background dev. (ADC)/sec.")
ax[2].set_xlim(350,2100)
ax[2].set_ylim(0,2)
plt.savefig("test.png",bbox_inches="tight",dpi=300)
#fig.tight_layout()
plt.show()