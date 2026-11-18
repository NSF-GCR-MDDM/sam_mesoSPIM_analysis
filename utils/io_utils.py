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
  if args.output[args.output.rfind(".")+1:] not in ["root"]:
    print("Invalid output file type! Output must be .root")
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

#############################
##WRITE 2D CLUSTERS TO FILE##
#############################
def write_to_file(out_filename,results):
  pix_dtypes = {"pix_label2D":np.int32,
                "pix_x":np.uint16,
                "pix_y":np.uint16,
                "pix_x_um":np.float32,
                "pix_y_um":np.float32,
                "pix_z_um":np.float32,
                "pix_intensity":np.float32,
                "pix_frameNum":np.int32}

  #Start each column with an empty array so concatenating works with no clusters
  pix_columns = {name:[np.empty((0,),dtype=dtype)] for name,dtype in pix_dtypes.items()}

  frames = [results[frameNum] for frameNum in sorted(results)]
  nClusters = 0
  for frame in frames:
    nPixels = len(frame.coords)

    #Consecutive 2D labels, unique across the file
    unique_labels,frame_labels = np.unique(frame.labels,return_inverse=True)
    pix_columns["pix_label2D"].append(frame_labels+nClusters)
    nClusters += len(unique_labels)

    #coords are (row,col), i.e. (y,x)
    pix_columns["pix_x"].append(frame.coords[:,1])
    pix_columns["pix_y"].append(frame.coords[:,0])
    pix_columns["pix_x_um"].append(frame.img_x + frame.coords[:,1]*frame.pixel_size_um)
    pix_columns["pix_y_um"].append(frame.img_y + frame.coords[:,0]*frame.pixel_size_um)
    pix_columns["pix_z_um"].append(np.full(nPixels,frame.img_z))
    pix_columns["pix_intensity"].append(frame.intensities)
    pix_columns["pix_frameNum"].append(np.full(nPixels,frame.frameNum))

  pixels = {name:np.concatenate(arrays).astype(pix_dtypes[name]) for name,arrays in pix_columns.items()}

  images = {"img_frameNum":np.array([frame.frameNum for frame in frames],dtype=np.int32),
            "img_x_um":np.array([frame.img_x for frame in frames],dtype=np.float64),
            "img_y_um":np.array([frame.img_y for frame in frames],dtype=np.float64),
            "img_z_um":np.array([frame.img_z for frame in frames],dtype=np.float64),
            "img_nRows":np.array([frame.nRows for frame in frames],dtype=np.int32),
            "img_nCols":np.array([frame.nCols for frame in frames],dtype=np.int32),
            "img_pixel_size_um":np.array([frame.pixel_size_um for frame in frames],dtype=np.float32),
            "img_nHotPixels":np.array([frame.n_hot_pixels for frame in frames],dtype=np.int32),
            "img_baseline":np.array([frame.baseline_estimate for frame in frames],dtype=np.float32),
            "img_baseline_dev":np.array([frame.residual_stdev_estimate for frame in frames],dtype=np.float32)}

  if out_filename.endswith(".root"):
    write_to_root(out_filename,pixels,images)
  else:
    print('Error! Only root output currently supported')
    sys.exit()

  print(f"Wrote output clusters to {out_filename}")

def write_to_root(out_filename,pixels,images):
  with up.recreate(out_filename) as out_file:
    for tree_name,table in [("clusters",pixels),("images",images)]:
      branch_types = {}
      for name in table:
        branch_types[name] = table[name].dtype
      tree = out_file.mktree(tree_name,branch_types)
      tree.extend(table)
      
##############################
##LOAD 2D CLUSTERS FROM FILE##
##############################
def load_cluster_file(inp_filename):
  if inp_filename.endswith(".root"):
    pixels,image_info = load_root_cluster_file(inp_filename)
  else:
    print("Error! Only root input currently supported")
    sys.exit()
  return pixels,image_info

def load_root_cluster_file(inp_filename):
  with up.open(inp_filename) as inp_file:
    pixels = inp_file["clusters"].arrays(library="np")
    image_info = inp_file["images"].arrays(library="np")
  return pixels,image_info

#############################
##WRITE 3D CLUSTERS TO FILE##
#############################
def write_3d_clusters(out_filename,pixels,image_info):
  if out_filename.endswith(".root"):
    write_to_root(out_filename,pixels,image_info)
  else:
    print("Error! Only ROOT output currently supported")
    sys.exit()