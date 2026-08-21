import sys
import h5py
import argparse
import numpy as np
import json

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
    print(f"Analysis uses dark frame from {darkFile}")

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
          "stack_frames_flag":stack_frames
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
  cluster_lengths = []

  #Image-level quantities
  img_frameNums = []
  img_xs = []
  img_ys = []
  img_zs = []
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
      cluster_lengths.append(frame.cluster_lengths)

    ################
    ##Image output##
    ################
    img_frameNums.append(frame.frameNum)
    img_xs.append(frame.img_x)
    img_ys.append(frame.img_y)
    img_zs.append(frame.img_z)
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
    pix_frameNums = np.array([])
    pix_img_xs = np.array([])
    pix_img_ys = np.array([])
    pix_img_zs = np.array([])
    pix_labels = np.array([])
    pix_xs = np.array([])
    pix_ys = np.array([])
    pix_intensities = np.array([])

  #Flatten cluster arrays
  if len(cluster_frameNums)>0:
    cluster_frameNums = np.concatenate(cluster_frameNums)
    cluster_img_xs = np.concatenate(cluster_img_xs)
    cluster_img_ys = np.concatenate(cluster_img_ys)
    cluster_img_zs = np.concatenate(cluster_img_zs)
    cluster_labels = np.concatenate(cluster_labels)
    cluster_integrals = np.concatenate(cluster_integrals)
    cluster_peaks = np.concatenate(cluster_peaks)
    cluster_lengths = np.concatenate(cluster_lengths)
  else:
    cluster_frameNums = np.array([])
    cluster_img_xs = np.array([])
    cluster_img_ys = np.array([])
    cluster_img_zs = np.array([])
    cluster_labels = np.array([])
    cluster_integrals = np.array([])
    cluster_peaks = np.array([])
    cluster_lengths = np.array([])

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
    out_file.create_dataset("cluster_label",data=cluster_labels)
    out_file.create_dataset("cluster_integral",data=cluster_integrals)
    out_file.create_dataset("cluster_peak_brightness",data=cluster_peaks)
    out_file.create_dataset("cluster_length_um",data=cluster_lengths)

    #Image-level
    out_file.create_dataset("img_frameNum",data=np.asarray(img_frameNums))
    out_file.create_dataset("img_x",data=np.asarray(img_xs))
    out_file.create_dataset("img_y",data=np.asarray(img_ys))
    out_file.create_dataset("img_z",data=np.asarray(img_zs))
    out_file.create_dataset("img_nHotPixels",data=np.asarray(img_nHotPixels))
    out_file.create_dataset("img_baseline",data=np.asarray(img_baselines))
    out_file.create_dataset("img_baseline_dev",data=np.asarray(img_baseline_devs))

def write_to_root(out_filename,frame_info):
  import ROOT
  from array import array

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
  cluster_label = array("i",[0])
  cluster_integral = array("f",[0])
  cluster_peak_brightness = array("f",[0])
  cluster_length_um = array("f",[0])

  cluster_tree.Branch("frameNum",frameNum,"frameNum/I")
  cluster_tree.Branch("img_x",img_x,"img_x/D")
  cluster_tree.Branch("img_y",img_y,"img_y/D")
  cluster_tree.Branch("img_z",img_z,"img_z/D")
  cluster_tree.Branch("cluster_label",cluster_label,"cluster_label/I")
  cluster_tree.Branch("cluster_integral",cluster_integral,"cluster_integral/F")
  cluster_tree.Branch("cluster_peak_brightness",cluster_peak_brightness,"cluster_peak_brightness/F")
  cluster_tree.Branch("cluster_length_um",cluster_length_um,"cluster_length_um/F")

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
  img_nHotPixels = array("i",[0])
  img_baseline = array("f",[0])
  img_baseline_dev = array("f",[0])

  image_tree.Branch("frameNum",img_frameNum,"frameNum/I")
  image_tree.Branch("img_x",image_x,"img_x/D")
  image_tree.Branch("img_y",image_y,"img_y/D")
  image_tree.Branch("img_z",image_z,"img_z/D")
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
      cluster_label[0] = label
      cluster_integral[0] = frame.cluster_integrals[i]
      cluster_peak_brightness[0] = frame.cluster_peaks[i]
      cluster_length_um[0] = frame.cluster_lengths[i]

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
  cluster_tree.Write()
  image_tree.Write()
  out_file.Close()