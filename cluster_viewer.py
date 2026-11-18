import sys
import argparse
import h5py
import numpy as np
import uproot as up
import matplotlib.pyplot as plt
from matplotlib.widgets import Button,Slider,TextBox
from scipy.ndimage import gaussian_filter
from PIL import Image

DEFAULT_WINDOW_UM = 200 #Default window size in um
DEFAULT_BLUR_SIGMA = 3 #Default Gaussian blur sigma for the raw panel, in pixels
USE_FIXED_COLOR_SCALE = True #True uses FIXED_VMIN to FIXED_VMAX for every cluster, blurred or not. False scales each cluster from its own noise
FIXED_VMIN = 0 #ADC
FIXED_VMAX = 100 #ADC
HIST_NBINS = 100 #Bins in the pixel value histogram below the image
LINE_PICK_DISTANCE_PX = 10 #How close a click must be to a vmin/vmax line to start dragging it, in screen pixels
DEFAULT_MONTAGE_FILENAME = "montage.gif" #Each "Add to montage" click adds the raw panel as one frame of this GIF
MONTAGE_FRAME_DURATION_MS = 1000 #How long each montage frame is shown
DEFAULT_EXTRA_FRAMES = 2 #Frames shown before and after a cluster's own frames, from the same stack

######################
##Load cluster pixels##
######################
def load_clusters(cluster_filename,force_2D):
  with up.open(cluster_filename) as inp_file:
    pixels = inp_file["clusters"].arrays(library="np")
    image_info = inp_file["images"].arrays(library="np")

  #3D files have pix_label3D, and are shown as 3D clusters unless 2D is forced
  if "pix_label3D" in pixels and not force_2D:
    use_3D = True
    label_name = "pix_label3D"
    print(f"Found pix_label3D in {cluster_filename}, showing 3D clusters")
  else:
    use_3D = False
    label_name = "pix_label2D"
    print(f"Showing 2D clusters from {cluster_filename}")

  #Sort pixels by label, so each cluster's pixels are one contiguous block
  order = np.argsort(pixels[label_name],kind="stable")
  for name in pixels:
    pixels[name] = pixels[name][order]

  #Start and end of each cluster's block
  cluster_labels = np.unique(pixels[label_name])
  starts = np.searchsorted(pixels[label_name],cluster_labels,side="left")
  ends = np.searchsorted(pixels[label_name],cluster_labels,side="right")
  return pixels,image_info,cluster_labels,starts,ends,use_3D

###########################################
##Build the windows for one cluster's slices##
###########################################
def is_same_stack(state,frameNum_a,frameNum_b):
  #Neighboring raw frames are in the same stack if the stage didn't move and z changed by about one step.
  #A change of position or a jump in z marks a stack boundary, even when two stacks share a position
  if state["raw_xs"][frameNum_a]!=state["raw_xs"][frameNum_b] or state["raw_ys"][frameNum_a]!=state["raw_ys"][frameNum_b]:
    return False
  dz = abs(state["raw_zs"][frameNum_b]-state["raw_zs"][frameNum_a])
  return dz<=2*state["raw_z_step_um"]

def load_cluster(state,label):
  i = np.searchsorted(state["cluster_labels"],label)
  start = state["starts"][i]
  end = state["ends"][i]
  pix_xs = state["pixels"]["pix_x"][start:end].astype(int)
  pix_ys = state["pixels"]["pix_y"][start:end].astype(int)
  frameNums = state["pixels"]["pix_frameNum"][start:end]
  intensities = state["pixels"]["pix_intensity"][start:end]

  #Fixed size window, centered on the cluster's centroid
  pixel_size_um = state["frame_pixel_sizes_um"][frameNums[0]]
  window_px = int(round(state["window_um"]/pixel_size_um))
  x0 = int(round(np.mean(pix_xs))) - window_px//2
  y0 = int(round(np.mean(pix_ys))) - window_px//2

  #Outline mask of the cluster's pixels in each of its own frames
  cluster_frameNums = np.unique(frameNums)
  cluster_masks = {}
  nPixels_outside = 0
  for frameNum in cluster_frameNums:
    mask = np.zeros((window_px,window_px),dtype=bool)
    in_frame = frameNums==frameNum
    rows = pix_ys[in_frame]-y0
    cols = pix_xs[in_frame]-x0
    inside = (rows>=0) & (rows<window_px) & (cols>=0) & (cols<window_px)
    mask[rows[inside],cols[inside]] = True
    nPixels_outside += np.sum(~inside)
    cluster_masks[frameNum] = mask

  #Slices: the cluster's own frames, plus extra frames before and after from the same stack in the raw file.
  #Extra frames can be outside the range the 2D analysis processed. Within a stack, frame order is z order
  slice_frameNums = []
  for frameNum in range(cluster_frameNums[0],cluster_frameNums[-1]+1):
    slice_frameNums.append(frameNum)

  #Extra frames before the cluster, stopping at the start of its stack
  frameNum = cluster_frameNums[0]
  for i in range(state["extra_frames"]):
    if frameNum-1<0 or not is_same_stack(state,frameNum-1,frameNum):
      break
    frameNum = frameNum-1
    slice_frameNums.insert(0,frameNum)

  #Extra frames after the cluster, stopping at the end of its stack
  frameNum = cluster_frameNums[-1]
  for i in range(state["extra_frames"]):
    if frameNum+1>=state["nRaw_frames"] or not is_same_stack(state,frameNum,frameNum+1):
      break
    frameNum = frameNum+1
    slice_frameNums.append(frameNum)

  raw_windows = []
  outline_masks = []
  outline_frameNums = []
  nRows = state["nRaw_rows"]
  nCols = state["nRaw_cols"]
  for frameNum in slice_frameNums:

    #Raw image window. Parts outside the image stay nan and are drawn black
    raw_window = np.full((window_px,window_px),np.nan)
    r0 = max(y0,0)
    r1 = min(y0+window_px,nRows)
    c0 = max(x0,0)
    c1 = min(x0+window_px,nCols)
    raw = state["data"][frameNum,r0:r1,c0:c1].astype(float)
    if state["dark_frame"] is not None:
      raw = raw - state["dark_frame"][r0:r1,c0:c1]
    raw_window[r0-y0:r1-y0,c0-x0:c1-x0] = raw
    raw_window = raw_window - np.nanmedian(raw_window)
    raw_windows.append(raw_window)

    #Outline from this frame if the cluster has pixels here, otherwise from the cluster's nearest frame
    nearest_frameNum = cluster_frameNums[np.argmin(np.abs(cluster_frameNums-frameNum))]
    outline_masks.append(cluster_masks[nearest_frameNum])
    outline_frameNums.append(nearest_frameNum)

  #Color scale shared by all slices, from the noise in the raw windows
  all_raw = []
  for raw_window in raw_windows:
    all_raw.append(raw_window[~np.isnan(raw_window)])
  all_raw = np.concatenate(all_raw)
  sigma = 1.4826*np.median(np.abs(all_raw-np.median(all_raw)))

  state["cluster"] = {"label":label,
                      "slice_frameNums":slice_frameNums,
                      "cluster_frameNums":cluster_frameNums,
                      "outline_masks":outline_masks,
                      "outline_frameNums":outline_frameNums,
                      "raw_windows":raw_windows,
                      "window_um":window_px*pixel_size_um,
                      "vmin":-2*sigma,
                      "vmax":6*sigma,
                      "nPixels":end-start,
                      "integral":np.sum(intensities),
                      "peak":np.max(intensities),
                      "nPixels_outside":nPixels_outside}

  #Start on the cluster's first frame
  state["slice"] = slice_frameNums.index(cluster_frameNums[0])

########
##Blur##
########
def blur_window(window,sigma):
  #nan pixels (outside the image) are set to 0 for the blur, then put back as nan
  outside = np.isnan(window)
  filled = np.where(outside,0,window)
  blurred = gaussian_filter(filled,sigma=sigma)
  blurred[outside] = np.nan
  return blurred

def update_blur(state):
  #Blurred raw windows for every slice of the current cluster, with their own color scale since blurring lowers the noise
  cluster = state["cluster"]
  cluster["blurred_windows"] = []
  all_blurred = []
  for raw_window in cluster["raw_windows"]:
    blurred = blur_window(raw_window,state["blur_sigma"])
    cluster["blurred_windows"].append(blurred)
    all_blurred.append(blurred[~np.isnan(blurred)])
  all_blurred = np.concatenate(all_blurred)
  sigma = 1.4826*np.median(np.abs(all_blurred-np.median(all_blurred)))
  cluster["blurred_vmin"] = -2*sigma
  cluster["blurred_vmax"] = 6*sigma

####################
##Draw and update##
####################
def get_raw_display(state):
  #The raw panel's window, color scale and title, as currently displayed
  cluster = state["cluster"]
  s = state["slice"]
  if state["blur_on"]:
    window = cluster["blurred_windows"][s]
    vmin = cluster["blurred_vmin"]
    vmax = cluster["blurred_vmax"]
    title = f"Cluster {cluster['label']}, frame {cluster['slice_frameNums'][s]}, blurred sigma = {state['blur_sigma']:g} px"
  else:
    window = cluster["raw_windows"][s]
    vmin = cluster["vmin"]
    vmax = cluster["vmax"]
    title = f"Cluster {cluster['label']}, frame {cluster['slice_frameNums'][s]}, no blur"
  if state["use_fixed_scale"]:
    vmin = state["vmin"]
    vmax = state["vmax"]
  return window,vmin,vmax,title

def draw_outline(state,ax,extent):
  #Solid on the cluster's own frames, dashed on extra frames, where the outline comes from the nearest cluster frame
  cluster = state["cluster"]
  s = state["slice"]
  mask = cluster["outline_masks"][s]
  if not np.any(mask):
    return None
  if cluster["outline_frameNums"][s]==cluster["slice_frameNums"][s]:
    linestyle = "solid"
  else:
    linestyle = "dashed"
  return ax.contour(mask.astype(float),levels=[0.5],colors="red",linewidths=1,linestyles=linestyle,extent=extent,origin="upper")

def draw_slice(state):
  cluster = state["cluster"]
  s = state["slice"]
  half = cluster["window_um"]/2
  extent = (-half,half,half,-half) #um from window center, row 0 at top

  raw_window,vmin,vmax,title = get_raw_display(state)
  draw_histogram(state,raw_window,vmin,vmax)
  update_level_boxes(state,vmin,vmax)
  state["raw_image"].set_data(raw_window)
  state["raw_image"].set_clim(vmin,vmax)
  state["raw_image"].set_extent(extent)
  state["ax_raw"].set_title(title)
  state["ax_raw"].set_xlim(-half,half)
  state["ax_raw"].set_ylim(half,-half)

  #Outline the cluster's pixels on the raw panel
  if state["contour"] is not None:
    state["contour"].remove()
  state["contour"] = draw_outline(state,state["ax_raw"],extent)

  frameNum = cluster["slice_frameNums"][s]
  if state["in_selection"]:
    position = f"({state['index']+1} of {len(state['labels'])})"
  else:
    position = "(not in selection)"
  if cluster["outline_frameNums"][s]==frameNum:
    frame_type = "Cluster frame"
  else:
    frame_type = f"Extra frame, outline from {cluster['outline_frameNums'][s]}"
  lines = [f"Cluster {cluster['label']}  {position}",
           "",
           f"Frame {frameNum}, slice {s+1} of {len(cluster['slice_frameNums'])}",
           f"z = {state['raw_zs'][frameNum]:.1f} um",
           frame_type,
           f"Cluster frames {cluster['cluster_frameNums'][0]} to {cluster['cluster_frameNums'][-1]}",
           "",
           f"nPixels = {cluster['nPixels']}",
           f"Integral = {cluster['integral']:.0f} ADC",
           f"Peak = {cluster['peak']:.0f} ADC"]
  if cluster["nPixels_outside"]>0:
    lines.append(f"WARNING: {cluster['nPixels_outside']} pixels outside window")
  state["info_text"].set_text("\n".join(lines))
  state["fig"].canvas.draw_idle()

def make_slider(state):
  #Remove the previous cluster's slider
  if state["slider"] is not None:
    state["slider"].disconnect_events()
    state["slider"] = None
  state["ax_slider"].clear()

  nSlices = len(state["cluster"]["slice_frameNums"])
  if nSlices>1:
    state["slider"] = Slider(state["ax_slider"],"Slice",1,nSlices,valinit=state["slice"]+1,valstep=1)
    state["slider"].on_changed(lambda value: on_slider(state,value))
  else:
    #Single slice, e.g. a 2D cluster with no extra frames: show a grayed out bar
    state["ax_slider"].set_facecolor("lightgray")
    state["ax_slider"].text(0.5,0.5,"Single slice",ha="center",va="center",color="gray",transform=state["ax_slider"].transAxes)
    state["ax_slider"].set_xticks([])
    state["ax_slider"].set_yticks([])

def display_cluster(state,label):
  load_cluster(state,label)
  update_blur(state)
  make_slider(state)
  draw_slice(state)

def show_cluster(state,index):
  state["index"] = index
  state["in_selection"] = True
  display_cluster(state,state["labels"][index])

def on_label(state,text):
  try:
    label = int(text)
  except ValueError:
    print(f"Cluster number must be an integer, you put {text}")
    return
  if label not in state["cluster_labels"]:
    print(f"Cluster {label} is not in the file")
    return

  #In the selection: jump to it, and Back/Next continue from there. Otherwise show it, and Back/Next continue from where we were
  matches = np.where(state["labels"]==label)[0]
  if len(matches)>0:
    show_cluster(state,matches[0])
  else:
    state["in_selection"] = False
    display_cluster(state,label)

def on_slider(state,value):
  state["slice"] = int(value)-1
  draw_slice(state)

def on_back(state):
  show_cluster(state,(state["index"]-1)%len(state["labels"]))

def on_next(state):
  show_cluster(state,(state["index"]+1)%len(state["labels"]))

def on_random(state):
  show_cluster(state,np.random.randint(len(state["labels"])))

def on_blur(state):
  state["blur_on"] = not state["blur_on"]
  if state["blur_on"]:
    state["button_blur"].label.set_text("Disable blur")
  else:
    state["button_blur"].label.set_text("Enable blur")
  draw_slice(state)

def on_sigma(state,text):
  try:
    sigma = float(text)
  except ValueError:
    print(f"Sigma must be a number, you put {text}")
    return
  if sigma<=0:
    print(f"Sigma must be positive, you put {text}")
    return
  state["blur_sigma"] = sigma
  update_blur(state)
  draw_slice(state)

################################
##Histogram and vmin/vmax lines##
################################
def draw_histogram(state,window,vmin,vmax):
  #Histogram of the displayed window's pixel values, raw or blurred, with log counts and the vmin/vmax lines
  ax = state["ax_hist"]
  ax.clear()
  values = window[~np.isnan(window)]
  ax.hist(values,bins=HIST_NBINS,histtype="step",color="black")
  ax.set_yscale("log")
  ax.set_xlabel("Pixel value (ADC)")
  #Padding so a line at the edge of the range isn't hidden on the axis border
  x_min = min(values.min(),vmin)
  x_max = max(values.max(),vmax)
  pad = 0.05*(x_max-x_min)
  ax.set_xlim(x_min-pad,x_max+pad)
  state["vmin_line"] = ax.axvline(vmin,color="red",linewidth=2)
  state["vmax_line"] = ax.axvline(vmax,color="red",linewidth=2)

def update_level_boxes(state,vmin,vmax):
  #Show the current levels in the text boxes. set_val also triggers the boxes' submit, so ignore that while updating
  state["updating_boxes"] = True
  state["vmin_box"].set_val(f"{vmin:.1f}")
  state["vmax_box"].set_val(f"{vmax:.1f}")
  state["updating_boxes"] = False

def set_levels(state,vmin,vmax):
  #Single place the levels change from the GUI. This switches to a fixed color scale for all clusters
  state["vmin"] = float(vmin)
  state["vmax"] = float(vmax)
  state["use_fixed_scale"] = True
  draw_slice(state)

def on_level_box(state):
  if state["updating_boxes"]:
    return
  try:
    vmin = float(state["vmin_box"].text)
    vmax = float(state["vmax_box"].text)
  except ValueError:
    print(f"vmin and vmax must be numbers, you put {state['vmin_box'].text} and {state['vmax_box'].text}")
    draw_slice(state)
    return
  if vmin>=vmax:
    print(f"Error! vmin ({vmin}) must be less than vmax ({vmax}), keeping current levels")
    draw_slice(state)
    return
  set_levels(state,vmin,vmax)

def on_press(state,event):
  #Start dragging the vmin or vmax line, whichever is closest to the click if it's close enough
  if event.inaxes!=state["ax_hist"]:
    return
  state["dragging"] = None
  closest_distance = LINE_PICK_DISTANCE_PX
  for name in ["vmin_line","vmax_line"]:
    line_x = state[name].get_xdata()[0]
    line_x_screen = state["ax_hist"].transData.transform((line_x,0))[0]
    distance = abs(event.x-line_x_screen)
    if distance<closest_distance:
      closest_distance = distance
      state["dragging"] = name

def on_motion(state,event):
  #Move the dragged line with the mouse. Levels only change when it's released
  if state["dragging"] is None or event.inaxes!=state["ax_hist"] or event.xdata is None:
    return
  state[state["dragging"]].set_xdata([event.xdata,event.xdata])
  state["fig"].canvas.draw_idle()

def on_release(state,event):
  if state["dragging"] is None:
    return
  state["dragging"] = None
  #Sorted so dragging one line past the other doesn't invert the image
  vmin = state["vmin_line"].get_xdata()[0]
  vmax = state["vmax_line"].get_xdata()[0]
  if vmin>vmax:
    vmin,vmax = vmax,vmin
  if vmin==vmax:
    draw_slice(state)
    return
  set_levels(state,vmin,vmax)

def make_montage_frame(state):
  #Redraw the raw panel as currently displayed in a small figure, and return it as an RGB image
  cluster = state["cluster"]
  s = state["slice"]
  half = cluster["window_um"]/2
  extent = (-half,half,half,-half)

  frame_fig,frame_ax = plt.subplots(figsize=(6,5.4))
  window,vmin,vmax,title = get_raw_display(state)
  frame_image = frame_ax.imshow(window,cmap=state["cmap"],interpolation="nearest",vmin=vmin,vmax=vmax,extent=extent)
  frame_fig.colorbar(frame_image,ax=frame_ax,label="Background-subtracted ADC")
  draw_outline(state,frame_ax,extent)
  frame_ax.set_title(title)
  frame_ax.set_xlabel("X (relative)")
  frame_ax.set_ylabel("Y (relative)")
  frame_fig.tight_layout()
  frame_fig.canvas.draw()
  frame = np.asarray(frame_fig.canvas.buffer_rgba())[:,:,:3].copy()
  plt.close(frame_fig)
  return frame

def on_add_to_montage(state):
  state["montage_frames"].append(make_montage_frame(state))

  #Rewrite the whole GIF, so it is always complete even if the viewer is closed
  images = []
  for frame in state["montage_frames"]:
    images.append(Image.fromarray(frame))
  images[0].save(state["montage_filename"],save_all=True,append_images=images[1:],duration=MONTAGE_FRAME_DURATION_MS,loop=0)
  frameNum = state["cluster"]["slice_frameNums"][state["slice"]]
  print(f"Added cluster {state['cluster']['label']}, frame {frameNum} to {state['montage_filename']}, {len(images)} frames")

#############
##Viewer##
#############
def run_viewer(cluster_filename,raw_filename,labels=None,force_2D=False,window_um=DEFAULT_WINDOW_UM,dark_filename=None,montage_filename=DEFAULT_MONTAGE_FILENAME,extra_frames=DEFAULT_EXTRA_FRAMES):
  pixels,image_info,cluster_labels,starts,ends,use_3D = load_clusters(cluster_filename,force_2D)

  if len(cluster_labels)==0:
    print(f"Error! No clusters in {cluster_filename}, exiting!")
    sys.exit()

  #Clusters to show: the ones passed in, otherwise all of them in order
  if labels is None:
    labels = cluster_labels
  else:
    for label in labels:
      if label not in cluster_labels:
        print(f"Error! Cluster {label} is not in {cluster_filename}, exiting!")
        sys.exit()
  labels = np.asarray(labels)

  #Look up each processed frame's pixel size by frame number
  frame_pixel_sizes_um = {}
  for frameNum,pixel_size_um in zip(image_info["img_frameNum"],image_info["img_pixel_size_um"]):
    frame_pixel_sizes_um[frameNum] = pixel_size_um

  #Optional dark frame, combined the same way as in the 2D analysis
  dark_frame = None
  if dark_filename is not None:
    from utils import img_utils
    with h5py.File(dark_filename,"r") as dark_file:
      dark_frame = img_utils.combine_darks(dark_file["data"])

  #Raw data stays open while the viewer runs. Only each window is read
  raw_file = h5py.File(raw_filename,"r")
  nRaw_frames,nRaw_rows,nRaw_cols = raw_file["data"].shape

  #Stage position and z of every frame in the raw file, for the extra frames
  raw_xs = raw_file["image_metadata"]["x"][:]
  raw_ys = raw_file["image_metadata"]["y"][:]
  raw_zs = raw_file["image_metadata"]["z"][:]

  #z step from neighboring raw frames. The median ignores the jumps between stacks
  if nRaw_frames>1:
    raw_z_step_um = np.median(np.abs(np.diff(raw_zs)))
  else:
    raw_z_step_um = 0

  #Image and slider on the left, text and controls in a column on the right
  fig = plt.figure(figsize=(13,9))
  ax_raw = fig.add_axes([0.06,0.33,0.55,0.61])
  ax_colorbar = fig.add_axes([0.62,0.33,0.012,0.61])
  ax_slider = fig.add_axes([0.09,0.235,0.52,0.03])
  ax_hist = fig.add_axes([0.09,0.06,0.52,0.13])
  fig.text(0.70,0.60,"Navigation",fontweight="bold")
  ax_label = fig.add_axes([0.80,0.53,0.12,0.045])
  ax_back = fig.add_axes([0.70,0.46,0.075,0.05])
  ax_next = fig.add_axes([0.785,0.46,0.075,0.05])
  ax_random = fig.add_axes([0.87,0.46,0.075,0.05])
  fig.text(0.70,0.38,"Display",fontweight="bold")
  ax_blur = fig.add_axes([0.70,0.31,0.10,0.05])
  ax_sigma = fig.add_axes([0.89,0.31,0.055,0.045])
  ax_vmin = fig.add_axes([0.74,0.24,0.07,0.045])
  ax_vmax = fig.add_axes([0.875,0.24,0.07,0.045])
  ax_montage = fig.add_axes([0.70,0.16,0.245,0.05])

  #nan pixels, outside the image, are drawn black
  cmap = plt.get_cmap("gray").copy()
  cmap.set_bad("black")
  empty = np.full((2,2),np.nan)
  raw_image = ax_raw.imshow(empty,cmap=cmap,interpolation="nearest")
  colorbar = fig.colorbar(raw_image,cax=ax_colorbar,label="Background-subtracted ADC")
  ax_raw.set_title("Raw image")
  ax_raw.set_xlabel("X (relative)")
  ax_raw.set_ylabel("Y (relative)")

  state = {"pixels":pixels,
           "cluster_labels":cluster_labels,
           "starts":starts,
           "ends":ends,
           "labels":labels,
           "frame_pixel_sizes_um":frame_pixel_sizes_um,
           "nRaw_frames":nRaw_frames,
           "nRaw_rows":nRaw_rows,
           "nRaw_cols":nRaw_cols,
           "raw_xs":raw_xs,
           "raw_ys":raw_ys,
           "raw_zs":raw_zs,
           "raw_z_step_um":raw_z_step_um,
           "extra_frames":extra_frames,
           "dark_frame":dark_frame,
           "raw_file":raw_file,
           "data":raw_file["data"],
           "window_um":window_um,
           "fig":fig,
           "ax_raw":ax_raw,
           "ax_slider":ax_slider,
           "ax_hist":ax_hist,
           "vmin_line":None,
           "vmax_line":None,
           "dragging":None,
           "updating_boxes":False,
           "raw_image":raw_image,
           "contour":None,
           "slider":None,
           "info_text":fig.text(0.70,0.93,"",va="top",family="monospace",fontsize=10),
           "cmap":cmap,
           "colorbar":colorbar,
           "use_3D":use_3D,
           "blur_on":False,
           "use_fixed_scale":USE_FIXED_COLOR_SCALE,
           "vmin":FIXED_VMIN,
           "vmax":FIXED_VMAX,
           "blur_sigma":DEFAULT_BLUR_SIGMA,
           "montage_filename":montage_filename,
           "montage_frames":[],
           "index":0,
           "in_selection":True,
           "slice":0}

  state["label_box"] = TextBox(ax_label,"Cluster # ")
  state["label_box"].on_submit(lambda text: on_label(state,text))

  state["button_back"] = Button(ax_back,"Back")
  state["button_next"] = Button(ax_next,"Next")
  state["button_random"] = Button(ax_random,"Random")
  state["button_back"].on_clicked(lambda event: on_back(state))
  state["button_next"].on_clicked(lambda event: on_next(state))
  state["button_random"].on_clicked(lambda event: on_random(state))

  state["button_blur"] = Button(ax_blur,"Enable blur")
  state["button_blur"].on_clicked(lambda event: on_blur(state))
  state["sigma_box"] = TextBox(ax_sigma,"Sigma (px) ",initial=f"{DEFAULT_BLUR_SIGMA:g}")
  state["sigma_box"].on_submit(lambda text: on_sigma(state,text))
  state["vmin_box"] = TextBox(ax_vmin,"vmin ",initial=f"{FIXED_VMIN:g}")
  state["vmin_box"].on_submit(lambda text: on_level_box(state))
  state["vmax_box"] = TextBox(ax_vmax,"vmax ",initial=f"{FIXED_VMAX:g}")
  state["vmax_box"].on_submit(lambda text: on_level_box(state))

  #Dragging the vmin/vmax lines on the histogram
  fig.canvas.mpl_connect("button_press_event",lambda event: on_press(state,event))
  fig.canvas.mpl_connect("motion_notify_event",lambda event: on_motion(state,event))
  fig.canvas.mpl_connect("button_release_event",lambda event: on_release(state,event))

  #Adds the displayed slice, in 2D or 3D mode
  state["button_montage"] = Button(ax_montage,"Add to montage")
  state["button_montage"].on_clicked(lambda event: on_add_to_montage(state))

  show_cluster(state,0)
  plt.show()

  #Returned so the buttons keep working in a notebook
  return state

if __name__=="__main__":
  parser = argparse.ArgumentParser(description="View 2D or 3D clusters next to the raw image")
  parser.add_argument("cluster_file", help="2D or 3D cluster ROOT file")
  parser.add_argument("raw_file", help="Raw HDF5 data file")
  parser.add_argument("--labels", type=int, nargs="+", default=None, help="Cluster labels to view, default is all")
  parser.add_argument("--2D", dest="force_2D", action="store_true", help="Show 2D clusters even if the file has 3D clusters")
  parser.add_argument("--window_um", type=float, default=DEFAULT_WINDOW_UM, help="Window size in um")
  parser.add_argument("--montage_file", type=str, default=DEFAULT_MONTAGE_FILENAME, help="GIF that Add to montage writes to")
  parser.add_argument("--extra_frames", type=int, default=DEFAULT_EXTRA_FRAMES, help="Frames shown before and after each cluster's own frames")
  parser.add_argument("--darkFile", type=str, default=None, help="Dark HDF5 filename")
  args = parser.parse_args()

  if not args.cluster_file.endswith(".root"):
    print("Error! Cluster file must end in .root, exiting!")
    sys.exit()
  if not args.raw_file.endswith(".h5"):
    print("Error! Raw file must end in .h5, exiting!")
    sys.exit()

  run_viewer(args.cluster_file,args.raw_file,args.labels,args.force_2D,args.window_um,args.darkFile,args.montage_file,args.extra_frames)
