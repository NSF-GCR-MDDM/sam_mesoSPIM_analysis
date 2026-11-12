import sys
import h5py
import argparse
import numpy as np
import json
import uproot as up
from utils import img_utils

def parse_args():
  """
  Parse and validate command-line arguments for the mesoSPIM analysis pipeline.

  Command-Line Arguments
  ----------------------
  input : str
      Input HDF5 filename containing the mesoSPIM image data.
  output : str
      Output filename. Supported extensions are ``.h5`` and ``.root``.
  --darkFile : str, optional
      HDF5 file containing dark frames used to construct the dark-frame
      correction.
  --startFrame : int, optional
      First frame to process. Defaults to 0.
  --endFrame : int, optional
      Frame at which to stop processing. Defaults to -1, which processes
      through the final frame.
  --config : str, optional
      Path to the JSONC-style configuration file. Defaults to
      ``config/default.jsonc``.
  --PLOT_CLUSTERS : flag, optional
      Run cluster finding single-threaded and display intermediate
      cluster-finding plots.
  --PLOT_INTEGRALS : flag, optional
      Run cluster integration single-threaded and display intermediate
      integration plots.
  --METADATA_ONLY : flag, optional
      Calculate image-level metadata without performing clustering or
      cluster integration.
  --STACK_FRAMES : flag, optional
      Average all frames sharing the same (img_x, img_y) position before
      cluster finding.
  --DISABLE_NEIGHBOR_FILTERING : flag, optional
      If set, disables requirement that clusters have component in one of the neighboring frames


  Returns
  -------
  dict
      Dictionary containing the validated filenames, frame range,
      configuration parameters, and processing flags.
  """
  parser = argparse.ArgumentParser(description="General 2D analysis of mesoSPIM images")
  parser.add_argument("input", help="HDF5 filename")
  parser.add_argument("output", help="Output HDF5 filename")
  parser.add_argument("--darkFile", type=str, default=None, help="Dark HDF5 filename")
  parser.add_argument("--startFrame", type=int, default=0, help="Frame to start on")
  parser.add_argument("--endFrame", type=int, default=-1, help="Frame to end on")
  parser.add_argument("--config", type=str, default="config/default.jsonc", help="Config file")
  parser.add_argument('--PLOT_CLUSTERS', action='store_true', help="Run single-threaded, plot stages of cluster-finding")
  parser.add_argument('--PLOT_INTEGRALS', action='store_true', help="Run single-threaded, plot stages of cluster-integration")
  parser.add_argument('--METADATA_ONLY', action='store_true', help="Only does crude approximation of image parameters, helpful for selecting fiducial cuts")
  parser.add_argument('--STACK_FRAMES', action='store_true', help="Stack all frames per (x,y) pair to a single image, find coords from stacked img") 
  parser.add_argument('--DISABLE_NEIGHBOR_FILTERING', action='store_true',help="Disable rejection of clusters without overlapping pixels in neighboring z slices")
  args = parser.parse_args()

  #Get light frames. Don't load into memory as the size can be large. Keep file handle
  inpFile = h5py.File(args.input, "r")
  if "data" not in inpFile:
    print("Error! No 'data' column in h5 file. Exiting!")
    sys.exit()

  #Check output type is appropriate
  if args.output[args.output.rfind(".")+1:] not in ["root","h5"]:
    print("Invalid output file type! Output must be .root or .h5")
    sys.exit()
    
  images = inpFile["data"]
  nImages = images.shape[0]
  inpFile.close()

  #Get dark frame filename
  if args.darkFile is not None:
    darkFile = h5py.File(args.darkFile, "r")
    if "data" not in darkFile:
      print(f"Error! No 'data' column in dark h5 file {args.darkFile}")
      sys.exit()
    darkFile.close()
    print(f"Analysis uses dark frame from {args.darkFile}")

  #Handle user-supplied start and end frame numbers
  startFrame = args.startFrame
  if startFrame < 0:
    startFrame = 0

  endFrame = args.endFrame
  if endFrame > nImages or endFrame==-1:
    endFrame = nImages
  if endFrame < startFrame:
    endFrame = startFrame

  #Load config file
  with open(args.config, "r") as f:
    lines = f.readlines()
    lines = [line.split("//", 1)[0] for line in lines]  #drop comments
    text = "".join(lines)
    config = json.loads(text)

  #Check if background estimate type is valid
  if "bgnd_estimate_type" in config:
    if not config["bgnd_estimate_type"] in ["median","cma"]:
      print(f"Invalid background_estimate_type in config! Choices are 'median' or 'cma'. You put {config['bgnd_estimate_type']}")
      sys.exit()
  else:
    print(f"No background_estimate_type provided in config! Choices are 'median' or 'cma'")
    sys.exit()

  #Enable plotting flags
  plot_clusters_flag=False
  if args.PLOT_CLUSTERS:
    plot_clusters_flag = True
    print("Plotting cluster output")
  plot_integrals_flag=False
  if args.PLOT_INTEGRALS:
    plot_integrals_flag = True
    print("Plotting integration output")
  #Do metadata analysis only flag
  metadata_only = False
  if args.METADATA_ONLY:
    metadata_only = True
    print("Calculating metadata only!")
  #Disable neighboring frame requirement for clusters
  disable_neighbor_filtering = False
  if args.DISABLE_NEIGHBOR_FILTERING:
    disable_neighbor_filtering = True
    print("Disabling neighbor requirement for clusters")
  #Decide whether we are stacking all frames together for cluster finding
  stack_frames = False
  xy_pairs = {}
  if args.STACK_FRAMES:
    stack_frames = True
    print("Stacking frames based on unique (img_x,img_y) types in data set")
  
  return {"input_filename":args.input,
          "output_filename":args.output,
          "dark_filename":args.darkFile,
          "start_frame_num":startFrame,
          "end_frame_num":endFrame,
          "config_args":config,
          "plot_clusters_flag":plot_clusters_flag,
          "plot_integrals_flag":plot_integrals_flag,
          "metadata_only_flag":metadata_only,
          "stack_frames_flag":stack_frames,
          "disable_neighbor_filtering":disable_neighbor_filtering
          }

def write_to_file(out_filename,results):
  """
  Write analysis results using the output format specified by the filename.

  Parameters
  ----------
  out_filename : str
      Output filename. Supported extensions are ``.h5`` and ``.root``.
  results : dict
      Dictionary of Frame objects containing the analysis results.

  Returns
  -------
  None
  """
  if out_filename.endswith(".root"):
    write_to_root(out_filename,results)
  elif out_filename.endswith(".h5"):
    write_to_h5(out_filename,results)
  print(f"Wrote output clusters to {out_filename}")

def write_to_h5(out_filename,frame_info):
  """
  Write processed frame, cluster, and pixel data to an HDF5 file.

  Parameters
  ----------
  out_filename : str
      Output HDF5 filename.
  frame_info : dict
      Dictionary of Frame objects indexed by frame number.

  Returns
  -------
  None
  """
  #Pixel-level quantities
  pix_frameNums = []
  pix_img_xs = []
  pix_img_ys = []
  pix_img_zs = []
  pix_labels = []
  pix_xs = []
  pix_ys = []
  pix_intensities = []

  #Cluster-level quantities
  cluster_frameNums = []
  cluster_img_xs = []
  cluster_img_ys = []
  cluster_img_zs = []
  cluster_labels = []
  cluster_integrals = []
  cluster_peaks = []
  cluster_lengths_um = []
  cluster_sizes_um2 = []
  cluster_x_sizes_um = []
  cluster_y_sizes_um = []

  #Image-level quantities
  img_frameNums = []
  img_xs = []
  img_ys = []
  img_zs = []
  img_nRows = []
  img_nCols = []
  img_pixel_size_um = []
  img_nHotPixels = []
  img_baselines = []
  img_baseline_devs = []

  for frame in frame_info.values():
    ################
    ##Pixel output##
    ################
    nPixels = len(frame.coords)

    if nPixels>0:
      pix_frameNums.append(np.full(nPixels,frame.frameNum,dtype=int))
      pix_img_xs.append(np.full(nPixels,frame.img_x))
      pix_img_ys.append(np.full(nPixels,frame.img_y))
      pix_img_zs.append(np.full(nPixels,frame.img_z))
      pix_labels.append(frame.labels)
      pix_xs.append(frame.coords[:,1])
      pix_ys.append(frame.coords[:,0])
      pix_intensities.append(frame.intensities)

    ##################
    ##Cluster output##
    ##################
    nClusters = len(frame.cluster_labels)

    if nClusters>0:
      cluster_frameNums.append(np.full(nClusters,frame.frameNum,dtype=int))
      cluster_img_xs.append(np.full(nClusters,frame.img_x))
      cluster_img_ys.append(np.full(nClusters,frame.img_y))
      cluster_img_zs.append(np.full(nClusters,frame.img_z))
      cluster_labels.append(frame.cluster_labels)
      cluster_integrals.append(frame.cluster_integrals)
      cluster_peaks.append(frame.cluster_peaks)
      cluster_lengths_um.append(frame.cluster_lengths_um)
      cluster_sizes_um2.append(frame.cluster_sizes_um2)
      cluster_x_sizes_um.append(frame.cluster_x_sizes_um)
      cluster_y_sizes_um.append(frame.cluster_y_sizes_um)

    ################
    ##Image output##
    ################
    img_frameNums.append(frame.frameNum)
    img_xs.append(frame.img_x)
    img_ys.append(frame.img_y)
    img_zs.append(frame.img_z)
    img_nRows.append(frame.nRows)
    img_nCols.append(frame.nCols)
    img_pixel_size_um.append(frame.pixel_size_um)
    img_nHotPixels.append(frame.n_hot_pixels)
    img_baselines.append(frame.baseline_estimate)
    img_baseline_devs.append(frame.residual_stdev_estimate)

  #Flatten pixel arrays
  if len(pix_frameNums)>0:
    pix_frameNums = np.concatenate(pix_frameNums)
    pix_img_xs = np.concatenate(pix_img_xs)
    pix_img_ys = np.concatenate(pix_img_ys)
    pix_img_zs = np.concatenate(pix_img_zs)
    pix_labels = np.concatenate(pix_labels)
    pix_xs = np.concatenate(pix_xs)
    pix_ys = np.concatenate(pix_ys)
    pix_intensities = np.concatenate(pix_intensities)
  else:
    pix_frameNums = np.empty((0,),dtype=int)
    pix_img_xs = np.empty((0,),dtype=float)
    pix_img_ys = np.empty((0,),dtype=float)
    pix_img_zs = np.empty((0,),dtype=float)
    pix_labels = np.empty((0,),dtype=int)
    pix_xs = np.empty((0,),dtype=int)
    pix_ys = np.empty((0,),dtype=int)
    pix_intensities = np.empty((0,),dtype=np.float32)

  #Flatten cluster arrays
  if len(cluster_frameNums)>0:
    cluster_frameNums = np.concatenate(cluster_frameNums)
    cluster_img_xs = np.concatenate(cluster_img_xs)
    cluster_img_ys = np.concatenate(cluster_img_ys)
    cluster_img_zs = np.concatenate(cluster_img_zs)
    cluster_labels = np.concatenate(cluster_labels)
    cluster_integrals = np.concatenate(cluster_integrals)
    cluster_peaks = np.concatenate(cluster_peaks)
    cluster_lengths_um = np.concatenate(cluster_lengths_um)
    cluster_sizes_um2 = np.concatenate(cluster_sizes_um2)
    cluster_x_sizes_um = np.concatenate(cluster_x_sizes_um)
    cluster_y_sizes_um = np.concatenate(cluster_y_sizes_um)
  else:  
    cluster_frameNums = np.empty((0,),dtype=int)
    cluster_img_xs = np.empty((0,),dtype=float)
    cluster_img_ys = np.empty((0,),dtype=float)
    cluster_img_zs = np.empty((0,),dtype=float)
    cluster_labels = np.empty((0,),dtype=int)
    cluster_integrals = np.empty((0,),dtype=np.float32)
    cluster_peaks = np.empty((0,),dtype=np.float32)
    cluster_lengths_um = np.empty((0,),dtype=np.float32)
    cluster_sizes_um2 = np.empty((0,),dtype=np.float32)
    cluster_x_sizes_um = np.empty((0,),dtype=np.float32)
    cluster_y_sizes_um = np.empty((0,),dtype=np.float32)

  #################
  ##Write datasets##
  #################
  with h5py.File(out_filename,"w") as out_file:
    #Pixel-level
    out_file.create_dataset("pix_frameNum",data=pix_frameNums)
    out_file.create_dataset("pix_img_x",data=pix_img_xs)
    out_file.create_dataset("pix_img_y",data=pix_img_ys)
    out_file.create_dataset("pix_img_z",data=pix_img_zs)
    out_file.create_dataset("pix_label",data=pix_labels)
    out_file.create_dataset("pix_x",data=pix_xs)
    out_file.create_dataset("pix_y",data=pix_ys)
    out_file.create_dataset("pix_intensity",data=pix_intensities)

    #Cluster-level
    out_file.create_dataset("cluster_frameNum",data=cluster_frameNums)
    out_file.create_dataset("cluster_img_x",data=cluster_img_xs)
    out_file.create_dataset("cluster_img_y",data=cluster_img_ys)
    out_file.create_dataset("cluster_img_z",data=cluster_img_zs)
    out_file.create_dataset("cluster_labels",data=cluster_labels)
    out_file.create_dataset("cluster_integrals",data=cluster_integrals)
    out_file.create_dataset("cluster_peaks",data=cluster_peaks)
    out_file.create_dataset("cluster_lengths_um",data=cluster_lengths_um)
    out_file.create_dataset("cluster_sizes_um2",data=cluster_sizes_um2)
    out_file.create_dataset("cluster_x_sizes_um",data=cluster_x_sizes_um)
    out_file.create_dataset("cluster_y_sizes_um",data=cluster_y_sizes_um)

    #Image-level
    out_file.create_dataset("img_frameNum",data=np.asarray(img_frameNums))
    out_file.create_dataset("img_x",data=np.asarray(img_xs))
    out_file.create_dataset("img_y",data=np.asarray(img_ys))
    out_file.create_dataset("img_z",data=np.asarray(img_zs))
    out_file.create_dataset("img_nHotPixels",data=np.asarray(img_nHotPixels))
    out_file.create_dataset("img_baseline",data=np.asarray(img_baselines))
    out_file.create_dataset("img_baseline_dev",data=np.asarray(img_baseline_devs))
    out_file.create_dataset("img_nRows",data=np.asarray(img_nRows))
    out_file.create_dataset("img_nCols",data=np.asarray(img_nCols))
    out_file.create_dataset("img_pixel_size_um",data=np.asarray(img_pixel_size_um))

def write_to_root(out_filename,frame_info):
  """
  Write processed cluster and image data to a ROOT file.

  Each entry in the cluster tree corresponds to one 2D cluster. Pixel
  coordinates, labels, and intensities belonging to each cluster are stored
  as vector branches. Image-level metadata is stored in a separate tree with
  one entry per image frame.

  Parameters
  ----------
  out_filename : str
      Output ROOT filename.
  frame_info : dict
      Dictionary of Frame objects indexed by frame number.

  Returns
  -------
  None
  """
  import ROOT
  from array import array

  out_file = ROOT.TFile(out_filename,"RECREATE")

  ##################
  ##Cluster TTree##
  ##################
  cluster_tree = ROOT.TTree("clusters","2D cluster information")

  #Cluster-level scalars
  frameNum = array("i",[0])
  img_x = array("d",[0])
  img_y = array("d",[0])
  img_z = array("d",[0])
  cluster_labels = array("i",[0])
  cluster_integrals = array("f",[0])
  cluster_peaks = array("f",[0])
  cluster_lengths_um = array("f",[0])
  cluster_sizes_um2 = array("f",[0])
  cluster_x_sizes_um = array("f",[0])
  cluster_y_sizes_um = array("f",[0])

  cluster_tree.Branch("frameNum",frameNum,"frameNum/I")
  cluster_tree.Branch("img_x",img_x,"img_x/D")
  cluster_tree.Branch("img_y",img_y,"img_y/D")
  cluster_tree.Branch("img_z",img_z,"img_z/D")
  cluster_tree.Branch("cluster_labels",cluster_labels,"cluster_labels/I")
  cluster_tree.Branch("cluster_integrals",cluster_integrals,"cluster_integrals/F")
  cluster_tree.Branch("cluster_peaks",cluster_peaks,"cluster_peaks/F")
  cluster_tree.Branch("cluster_lengths_um",cluster_lengths_um,"cluster_lengths_um/F")
  cluster_tree.Branch("cluster_sizes_um2",cluster_sizes_um2,"cluster_sizes_um2/F")
  cluster_tree.Branch("cluster_x_sizes_um",cluster_x_sizes_um,"cluster_x_sizes_um/F")
  cluster_tree.Branch("cluster_y_sizes_um",cluster_y_sizes_um,"cluster_y_sizes_um/F")

  #Pixel-level vectors
  pix_xs = ROOT.std.vector("unsigned short")()
  pix_ys = ROOT.std.vector("unsigned short")()
  pix_labels = ROOT.std.vector("int")()
  pix_intensities = ROOT.std.vector("float")()

  cluster_tree.Branch("pix_x",pix_xs)
  cluster_tree.Branch("pix_y",pix_ys)
  cluster_tree.Branch("pix_label",pix_labels)
  cluster_tree.Branch("pix_intensity",pix_intensities)

  ################
  ##Image TTree##
  ################
  image_tree = ROOT.TTree("images","Image metadata")

  img_frameNum = array("i",[0])
  image_x = array("d",[0])
  image_y = array("d",[0])
  image_z = array("d",[0])
  image_nCols = array("i",[0])
  image_nRows = array("i",[0])
  image_pixel_size_um = array("f",[0])
  img_nHotPixels = array("i",[0])
  img_baseline = array("f",[0])
  img_baseline_dev = array("f",[0])

  image_tree.Branch("frameNum",img_frameNum,"frameNum/I")
  image_tree.Branch("img_x",image_x,"img_x/D")
  image_tree.Branch("img_y",image_y,"img_y/D")
  image_tree.Branch("img_z",image_z,"img_z/D")
  image_tree.Branch("img_nRows",image_nRows,"img_nRows/I")
  image_tree.Branch("img_nCols",image_nCols,"img_nCols/I")
  image_tree.Branch("img_pixel_size_um",image_pixel_size_um,"img_pixel_size_um/F")
  image_tree.Branch("nHotPixels",img_nHotPixels,"nHotPixels/I")
  image_tree.Branch("baseline",img_baseline,"baseline/F")
  image_tree.Branch("baseline_dev",img_baseline_dev,"baseline_dev/F")

  ################
  ##Fill TTrees##
  ################
  for frame in frame_info.values():
    #Image-level information
    img_frameNum[0] = frame.frameNum
    image_x[0] = frame.img_x
    image_y[0] = frame.img_y
    image_z[0] = frame.img_z
    image_nRows[0] = frame.nRows
    image_nCols[0] = frame.nCols
    image_pixel_size_um[0] = frame.pixel_size_um
    img_nHotPixels[0] = frame.n_hot_pixels
    img_baseline[0] = frame.baseline_estimate
    img_baseline_dev[0] = frame.residual_stdev_estimate

    image_tree.Fill()

    #One entry per cluster
    for i,label in enumerate(frame.cluster_labels):
      cluster_mask = (frame.labels==label)
      cluster_coords = frame.coords[cluster_mask]
      cluster_intensities = frame.intensities[cluster_mask]

      frameNum[0] = frame.frameNum
      img_x[0] = frame.img_x
      img_y[0] = frame.img_y
      img_z[0] = frame.img_z
      cluster_labels[0] = label
      cluster_integrals[0] = frame.cluster_integrals[i]
      cluster_peaks[0] = frame.cluster_peaks[i]
      cluster_lengths_um[0] = frame.cluster_lengths_um[i]
      cluster_sizes_um2[0] = frame.cluster_sizes_um2[i]
      cluster_x_sizes_um[0] = frame.cluster_x_sizes_um[i]
      cluster_y_sizes_um[0] = frame.cluster_y_sizes_um[i]

      #Clear vectors from previous cluster
      pix_xs.clear()
      pix_ys.clear()
      pix_labels.clear()
      pix_intensities.clear()

      #Fill pixel vectors for this cluster
      for coord,pix_label,intensity in zip(cluster_coords,frame.labels[cluster_mask],cluster_intensities):
        pix_xs.push_back(int(coord[1]))
        pix_ys.push_back(int(coord[0]))
        pix_labels.push_back(int(pix_label))
        pix_intensities.push_back(float(intensity))

      cluster_tree.Fill()

  ################
  ##Write output##
  ################
  out_file.cd()
  cluster_tree.Write("",ROOT.TObject.kOverwrite)
  image_tree.Write("",ROOT.TObject.kOverwrite)
  out_file.Close()

def load_cluster_file(inp_filename):
  if inp_filename.endswith(".root"):
    cluster_dict = load_root_cluster_file(inp_filename)
  #else:
  #  cluster_dict = load_h5_cluster_file(inp_filename)
  return cluster_dict

def load_root_cluster_file(inp_filename):
  """
  Load a ROOT cluster file into a dictionary of Frame objects.

  Parameters
  ----------
  inp_filename : str
      Input ROOT filename.

  Returns
  -------
  dict
      Dictionary of Frame objects indexed by frame number.
  """

  frame_info = {}
  with up.open(inp_filename) as inp_file:
    image_tree = inp_file["images"]

    frameNums = image_tree["frameNum"].array(library="np")
    img_xs = image_tree["img_x"].array(library="np")
    img_ys = image_tree["img_y"].array(library="np")
    img_zs = image_tree["img_z"].array(library="np")
    img_nRows = image_tree["img_nRows"].array(library="np")
    img_nCols = image_tree["img_nCols"].array(library="np")
    img_pixel_size_um = image_tree["img_pixel_size_um"].array(library="np")
    img_baseline_residuals = image_tree["baseline_dev"].array(library="np")

    #Per pixel quantities
    coords = {}
    labels = {}
    intensities = {}

    #Make a blank Frame for each frame
    for i,frameNum in enumerate(frameNums):
      frame_info[frameNum] = img_utils.Frame(frameNum,img_xs[i],img_ys[i],img_zs[i],img_nRows[i],img_nCols[i],img_pixel_size_um[i])
      frame_info[frameNum].residual_stdev_estimate = img_baseline_residuals[i]

    ###################
    ##2D cluster data##
    ###################
    cluster_tree = inp_file["clusters"]

    clusters = cluster_tree.arrays(["frameNum",
                                    "cluster_labels","cluster_integrals","cluster_peaks","cluster_lengths_um","cluster_sizes_um2",
                                    "pix_x","pix_y","pix_intensity"],
                                    library="ak")
    for i in range(len(clusters)):
      frameNum = clusters["frameNum"][i]
      label = clusters["cluster_labels"][i]

      frame = frame_info[frameNum]

      pix_x = np.asarray(clusters["pix_x"][i],dtype=int)
      pix_y = np.asarray(clusters["pix_y"][i],dtype=int)
      pix_intensities = np.asarray(clusters["pix_intensity"][i],dtype=np.float32)

      pix_coords = np.column_stack((pix_y,pix_x))
      pix_labels = np.full(len(pix_coords),label,dtype=int)

      #Pixel-level quantities
      frame.coords = np.concatenate((frame.coords,pix_coords))
      frame.labels = np.concatenate((frame.labels,pix_labels))
      frame.intensities = np.concatenate((frame.intensities,pix_intensities))

      #2D cluster-level quantities
      frame.cluster_labels = np.append(frame.cluster_labels,label)
      frame.cluster_integrals = np.append(frame.cluster_integrals,clusters["cluster_integrals"][i])
      frame.cluster_peaks = np.append(frame.cluster_peaks,clusters["cluster_peaks"][i])
      frame.cluster_lengths_um = np.append(frame.cluster_lengths_um,clusters["cluster_lengths_um"][i])
      frame.cluster_sizes_um2 = np.append(frame.cluster_sizes_um2,clusters["cluster_sizes_um2"][i])

  return frame_info

#def load_h5_cluster_file(inp_filename):

def write_3d_clusters(out_filename,clusters_dict):
  if out_filename.endswith(".root"):
    write_3d_clusters_root(out_filename,clusters_dict)
  else:
    write_3d_clusters_h5(out_filename,clusters_dict)

def write_3d_clusters_h5(out_filename,clusters_dict):

  ########################
  ##Pixel-level quantities##
  ########################
  pix_cluster_labels = []
  xs_um = []
  ys_um = []
  zs_um = []
  intensities = []
  frameNums = []

  ##########################
  ##3D cluster quantities##
  ##########################
  cluster_labels = []
  pixel_sizes_um = []

  x_sizes_um = []
  y_sizes_um = []
  z_sizes_um = []

  center_xs_um = []
  center_ys_um = []
  center_zs_um = []

  lengths_um = []
  volumes_um3 = []
  integrals = []
  peaks = []

  ##################################
  ##Constituent 2D cluster quantities##
  ##################################
  twoD_cluster_labels = []
  twoD_lengths_um = []
  twoD_sizes_um2 = []
  twoD_integrals = []
  twoD_peaks = []
  twoD_relative_zs_um = []
  twoD_residual_stdev_estimates = []

  for label,cluster in clusters_dict.items():
    ################
    ##Pixel output##
    ################
    nPixels = len(cluster.xs_um)

    pix_cluster_labels.append(np.full(nPixels,label,dtype=int))
    xs_um.append(cluster.xs_um)
    ys_um.append(cluster.ys_um)
    zs_um.append(cluster.zs_um)
    intensities.append(cluster.intensities)
    frameNums.append(cluster.pix_frameNums)

    #######################
    ##3D cluster output##
    #######################
    cluster_labels.append(label)
    pixel_sizes_um.append(cluster.pixel_size_um)

    x_sizes_um.append(cluster.x_size_um)
    y_sizes_um.append(cluster.y_size_um)
    z_sizes_um.append(cluster.z_size_um)

    center_xs_um.append(cluster.center_x_um)
    center_ys_um.append(cluster.center_y_um)
    center_zs_um.append(cluster.center_z_um)

    lengths_um.append(cluster.length_um)
    volumes_um3.append(cluster.volume_um3)
    integrals.append(cluster.integral)
    peaks.append(cluster.peak)

    ######################
    ##2D cluster output##
    ######################
    nTwoD = len(cluster.twoD_lengths_um)

    twoD_cluster_labels.append(np.full(nTwoD,label,dtype=int))
    twoD_lengths_um.append(cluster.twoD_lengths_um)
    twoD_sizes_um2.append(cluster.twoD_sizes_um2)
    twoD_integrals.append(cluster.twoD_integrals)
    twoD_peaks.append(cluster.twoD_peaks)
    twoD_relative_zs_um.append(cluster.twoD_relative_zs_um)
    twoD_residual_stdev_estimates.append(cluster.twoD_residual_stdev_estimates)

  ##################
  ##Flatten arrays##
  ##################
  if len(clusters_dict)==0:
    pix_cluster_labels = xs_um = ys_um = zs_um = intensities = frameNums = [np.empty((0,))]
    twoD_cluster_labels = twoD_lengths_um = twoD_sizes_um2 = twoD_integrals = twoD_peaks = twoD_relative_zs_um = twoD_residual_stdev_estimates = [np.empty((0,))]

  pix_cluster_labels = np.concatenate(pix_cluster_labels)
  xs_um = np.concatenate(xs_um)
  ys_um = np.concatenate(ys_um)
  zs_um = np.concatenate(zs_um)
  intensities = np.concatenate(intensities)
  frameNums = np.concatenate(frameNums)

  twoD_cluster_labels = np.concatenate(twoD_cluster_labels)
  twoD_lengths_um = np.concatenate(twoD_lengths_um)
  twoD_sizes_um2 = np.concatenate(twoD_sizes_um2)
  twoD_integrals = np.concatenate(twoD_integrals)
  twoD_peaks = np.concatenate(twoD_peaks)
  twoD_relative_zs_um = np.concatenate(twoD_relative_zs_um)
  twoD_residual_stdev_estimates = np.concatenate(twoD_residual_stdev_estimates)

  ##################
  ##Write datasets##
  ##################
  with h5py.File(out_filename,"w") as out_file:

    #Pixel-level
    out_file.create_dataset("pix_cluster_label",data=pix_cluster_labels)
    out_file.create_dataset("pix_x_um",data=xs_um)
    out_file.create_dataset("pix_y_um",data=ys_um)
    out_file.create_dataset("pix_z_um",data=zs_um)
    out_file.create_dataset("pix_intensity",data=intensities)
    out_file.create_dataset("pix_frameNums",data=frameNums)

    #3D cluster-level
    out_file.create_dataset("cluster_label",data=np.asarray(cluster_labels))
    out_file.create_dataset("cluster_pixel_size_um",data=np.asarray(pixel_sizes_um))

    out_file.create_dataset("cluster_x_size_um",data=np.asarray(x_sizes_um))
    out_file.create_dataset("cluster_y_size_um",data=np.asarray(y_sizes_um))
    out_file.create_dataset("cluster_z_size_um",data=np.asarray(z_sizes_um))

    out_file.create_dataset("cluster_center_x_um",data=np.asarray(center_xs_um))
    out_file.create_dataset("cluster_center_y_um",data=np.asarray(center_ys_um))
    out_file.create_dataset("cluster_center_z_um",data=np.asarray(center_zs_um))

    out_file.create_dataset("cluster_length_um",data=np.asarray(lengths_um))
    out_file.create_dataset("cluster_volume_um3",data=np.asarray(volumes_um3))
    out_file.create_dataset("cluster_integral",data=np.asarray(integrals))
    out_file.create_dataset("cluster_peak",data=np.asarray(peaks))

    #Constituent 2D cluster-level
    out_file.create_dataset("twoD_cluster_label",data=twoD_cluster_labels)
    out_file.create_dataset("twoD_length_um",data=twoD_lengths_um)
    out_file.create_dataset("twoD_size_um2",data=twoD_sizes_um2)
    out_file.create_dataset("twoD_integral",data=twoD_integrals)
    out_file.create_dataset("twoD_peak",data=twoD_peaks)
    out_file.create_dataset("twoD_relative_z_um",data=twoD_relative_zs_um)
    out_file.create_dataset("twoD_residual_stdev_estimate",data=twoD_residual_stdev_estimates)


def write_3d_clusters_root(out_filename,clusters_dict):
  import ROOT
  from array import array

  out_file = ROOT.TFile(out_filename,"RECREATE")

  cluster_tree = ROOT.TTree("clusters","3D cluster information")

  ########################
  ##3D cluster properties##
  ########################
  cluster_label = array("i",[0])
  pixel_size_um = array("f",[0])

  x_size_um = array("f",[0])
  y_size_um = array("f",[0])
  z_size_um = array("f",[0])

  center_x_um = array("f",[0])
  center_y_um = array("f",[0])
  center_z_um = array("f",[0])

  length_um = array("f",[0])
  volume_um3 = array("f",[0])
  integral = array("f",[0])
  peak = array("f",[0])

  cluster_tree.Branch("cluster_label",cluster_label,"cluster_label/I")
  cluster_tree.Branch("pixel_size_um",pixel_size_um,"pixel_size_um/F")

  cluster_tree.Branch("x_size_um",x_size_um,"x_size_um/F")
  cluster_tree.Branch("y_size_um",y_size_um,"y_size_um/F")
  cluster_tree.Branch("z_size_um",z_size_um,"z_size_um/F")

  cluster_tree.Branch("center_x_um",center_x_um,"center_x_um/F")
  cluster_tree.Branch("center_y_um",center_y_um,"center_y_um/F")
  cluster_tree.Branch("center_z_um",center_z_um,"center_z_um/F")

  cluster_tree.Branch("length_um",length_um,"length_um/F")
  cluster_tree.Branch("volume_um3",volume_um3,"volume_um3/F")
  cluster_tree.Branch("integral",integral,"integral/F")
  cluster_tree.Branch("peak",peak,"peak/F")

  ######################
  ##3D pixel quantities##
  ######################
  pix_x_um = ROOT.std.vector("float")()
  pix_y_um = ROOT.std.vector("float")()
  pix_z_um = ROOT.std.vector("float")()
  pix_intensity = ROOT.std.vector("float")()
  pix_frameNums = ROOT.std.vector("int")()
  
  cluster_tree.Branch("pix_x_um",pix_x_um)
  cluster_tree.Branch("pix_y_um",pix_y_um)
  cluster_tree.Branch("pix_z_um",pix_z_um)
  cluster_tree.Branch("pix_intensity",pix_intensity)
  cluster_tree.Branch("pix_frameNums",pix_frameNums)

  ######################################
  ##Constituent 2D cluster quantities##
  ######################################
  twoD_length_um = ROOT.std.vector("float")()
  twoD_size_um2 = ROOT.std.vector("float")()
  twoD_integral = ROOT.std.vector("float")()
  twoD_peak = ROOT.std.vector("float")()
  twoD_relative_z_um = ROOT.std.vector("float")()
  twoD_residual_stdev_estimate = ROOT.std.vector("float")()

  cluster_tree.Branch("twoD_length_um",twoD_length_um)
  cluster_tree.Branch("twoD_size_um2",twoD_size_um2)
  cluster_tree.Branch("twoD_integral",twoD_integral)
  cluster_tree.Branch("twoD_peak",twoD_peak)
  cluster_tree.Branch("twoD_relative_z_um",twoD_relative_z_um)
  cluster_tree.Branch("twoD_residual_stdev_estimate",twoD_residual_stdev_estimate)

  #################
  ##Fill the tree##
  #################
  for label,cluster in clusters_dict.items():

    #3D cluster properties
    cluster_label[0] = label
    pixel_size_um[0] = cluster.pixel_size_um

    x_size_um[0] = cluster.x_size_um
    y_size_um[0] = cluster.y_size_um
    z_size_um[0] = cluster.z_size_um

    center_x_um[0] = cluster.center_x_um
    center_y_um[0] = cluster.center_y_um
    center_z_um[0] = cluster.center_z_um

    length_um[0] = cluster.length_um
    volume_um3[0] = cluster.volume_um3
    integral[0] = cluster.integral
    peak[0] = cluster.peak

    #Clear vectors from previous 3D cluster
    pix_x_um.clear()
    pix_y_um.clear()
    pix_z_um.clear()
    pix_intensity.clear()
    pix_frameNums.clear()

    twoD_length_um.clear()
    twoD_size_um2.clear()
    twoD_integral.clear()
    twoD_peak.clear()
    twoD_relative_z_um.clear()
    twoD_residual_stdev_estimate.clear()

    #Fill pixel vectors
    for x,y,z,intensity_val,frameNum in zip(cluster.xs_um,
                                   cluster.ys_um,
                                   cluster.zs_um,
                                   cluster.intensities,
                                   cluster.pix_frameNums):
      pix_x_um.push_back(float(x))
      pix_y_um.push_back(float(y))
      pix_z_um.push_back(float(z))
      pix_intensity.push_back(float(intensity_val))
      pix_frameNums.push_back(int(frameNum))

    #Fill constituent 2D cluster vectors
    for length,size,integral_val,peak_val,z,residual in zip(
        cluster.twoD_lengths_um,
        cluster.twoD_sizes_um2,
        cluster.twoD_integrals,
        cluster.twoD_peaks,
        cluster.twoD_relative_zs_um,
        cluster.twoD_residual_stdev_estimates):

      twoD_length_um.push_back(float(length))
      twoD_size_um2.push_back(float(size))
      twoD_integral.push_back(float(integral_val))
      twoD_peak.push_back(float(peak_val))
      twoD_relative_z_um.push_back(float(z))
      twoD_residual_stdev_estimate.push_back(float(residual))

    cluster_tree.Fill()

  ################
  ##Write output##
  ################
  out_file.cd() 
  cluster_tree.Write("",ROOT.TObject.kOverwrite)
  out_file.Close()