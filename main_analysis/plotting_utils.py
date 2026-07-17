import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
from astropy.stats import mad_std
from scipy import ndimage
from skimage.segmentation import find_boundaries
from scipy import ndimage

def showPlots(plot_images):
  frameNum = plot_images["frameNum"]
  raw = plot_images["raw"]
  coords = plot_images["coords"]
  labels = plot_images["labels"]

  min_per=20
  max_per=99

  images = [plot_images["raw"],plot_images["dark_and_hot_pix_corrected"],plot_images["bgnd_estimate"],
            plot_images["bgnd_subtracted"],plot_images["blurred"],plot_images["threshold_mask"],plot_images["threshold_mask"],plot_images["raw"]]
  titles = ["Raw","Dark and hot-pix corrected","Bgnd","Bgnd-subtracted","Blurred","Threshold Mask","Clustered on threshold","Clustered on raw"]
  outlines = [False,False,False,False,False,False,True,True]

  fig,axs = plt.subplots(2,4,figsize=(16,8),sharex=True,sharey=True)

  for ax,image,title,outline in zip(axs.flat,images,titles,outlines):
    if image is not None:
      if image.dtype==bool:
        ax.imshow(image,vmin=0,vmax=1,cmap="gray")
      else:
        vmin = np.nanpercentile(image,min_per)
        vmax = np.nanpercentile(image,max_per)
        ax.imshow(image,vmin=vmin,vmax=vmax,cmap="gray")

      if outline and coords is not None and len(coords)>0:
        for label in np.unique(labels):
          outline_mask = np.zeros(raw.shape,dtype=bool)
          cluster_coords = coords[labels==label]
          outline_mask[cluster_coords[:,0],cluster_coords[:,1]] = True
          ax.contour(outline_mask.astype(float),levels=[0.5],colors="red",linewidths=1.5)

    ax.set_title(title)
    ax.axis("off")
    #ax.set_xlim(500,2000)
    #ax.set_ylim(2000,500)

  if isinstance(frameNum,list):
    fig.suptitle(f"Stacked frames {frameNum}")
  else:
    fig.suptitle(f"Frame {frameNum}")

  plt.tight_layout(rect=[0,0,1,0.96])
  plt.savefig("all.png",dpi=300,bbox_inches="tight")
  plt.show()
  plt.close(fig)