import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
from astropy.stats import mad_std
from scipy import ndimage
from skimage.segmentation import find_boundaries
from scipy import ndimage

def show_cluster_plots(plot_images):
  """
    Display intermediate images from the 2D cluster-finding pipeline.

    The raw image, corrected image, estimated background, background-subtracted
    image, blurred image, threshold mask, and final clustered pixels are shown
    in a shared-axis grid. Clustered pixels are outlined on the final threshold
    mask and raw-image panels.

    Parameters
    ----------
    plot_images : dict
        Dictionary containing the intermediate images and clustering results.
        Expected entries are ``raw``, ``dark_and_hot_pix_corrected``,
        ``bgnd_estimate``, ``bgnd_subtracted``, ``blurred``,
        ``threshold_mask``, ``coords``, and ``labels``.

    Returns
    -------
    None
  """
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
        im = ax.imshow(image,vmin=vmin,vmax=vmax,cmap="gray")  
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04)

      if outline and coords is not None and len(coords)>0:
        outline_mask = np.zeros(raw.shape,dtype=bool)
        outline_mask[coords[:,0],coords[:,1]] = True
        ax.contour(outline_mask.astype(float),
                  levels=[0.5],
                  colors="red",
                  linewidths=1.5)

      if title in ["Raw","Clustered on raw"] and plot_images.get("hot_pixels") is not None:
        hot_ys,hot_xs = np.nonzero(plot_images["hot_pixels"])
        ax.scatter(hot_xs,hot_ys,s=12,facecolors="none",edgecolors="cyan",linewidths=0.8)

    ax.set_title(title)
    ax.axis("off")
    #ax.set_xlim(500,2000)
    #ax.set_ylim(2000,500)

  plt.tight_layout(rect=[0,0,1,0.96])
  plt.savefig("all.png",dpi=300,bbox_inches="tight")
  plt.show()
  plt.close(fig)



def show_integral_plots(plot_images):
  """
  Display intermediate images from the cluster-integration pipeline.

  The raw image, corrected image, background mask, interpolated background,
  background-subtracted image, and integrated cluster regions are shown in
  a shared-axis grid. Clustered pixels are outlined on the final integrated
  image.

  Parameters
  ----------
  plot_images : dict
      Dictionary containing the intermediate images and clustering results.
      Expected entries are ``raw``, ``dark_and_hot_pix_corrected``,
      ``masked``, ``bgnd``, ``bgnd_subtracted``, ``coords``, and ``labels``.

  Returns
  -------
  None
  """
  raw = plot_images["raw"]
  coords = plot_images["coords"]
  labels = plot_images["labels"]

  min_per=20
  max_per=99

  images = [plot_images["raw"],plot_images["dark_and_hot_pix_corrected"],plot_images["masked"],
            plot_images["bgnd"],plot_images["bgnd_subtracted"],plot_images["bgnd_subtracted"]]
  titles = ["Raw","Dark and hot-pix corrected","Background Mask",
            "Interpolated Bgnd","Bgnd-subtracted","Integrated Clusters"]
  outlines = [False,False,False,False,False,True]

  fig,axs = plt.subplots(2,3,figsize=(12,8),sharex=True,sharey=True)

  for ax,image,title,outline in zip(axs.flat,images,titles,outlines):
    if image is not None:
      if image.dtype==bool:
        ax.imshow(image,vmin=0,vmax=1,cmap="gray")
      else:
        if title=="Bgnd-subtracted" or title=="Integrated Clusters":
          signal_pixels = image[~plot_images["masked"]]

          if len(signal_pixels)>0:
            vmin = np.nanpercentile(signal_pixels,min_per)
            vmax = np.nanpercentile(signal_pixels,max_per)
          else:
            vmin = np.nanmin(image)
            vmax = np.nanmax(image)
        else:
          vmin = np.nanpercentile(image,min_per)
          vmax = np.nanpercentile(image,max_per)

        im = ax.imshow(image,vmin=vmin,vmax=vmax,cmap="gray")
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04)

      if outline and coords is not None and len(coords)>0:
        outline_mask = np.zeros(raw.shape,dtype=bool)
        outline_mask[coords[:,0],coords[:,1]] = True
        ax.contour(outline_mask.astype(float),
                  levels=[0.5],
                  colors="red",
                  linewidths=1.5)

    ax.set_title(title)
    ax.axis("off")

  plt.tight_layout(rect=[0,0,1,0.96])
  plt.savefig("integral.png",dpi=300,bbox_inches="tight")
  plt.show()
  plt.close(fig)