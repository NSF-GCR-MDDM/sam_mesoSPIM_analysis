import sys
import numpy as np
from utils import io_utils, img_utils, cluster_3d_utils

#################
##IO Processing##
#################
if not len(sys.argv)==3:
  print("Error! Usage is \n\tpython 3d_clusterer.py <inpFile> <outFile>")
  print("Where input and output files are .root files.\nExiting!")
  sys.exit(1)

if not sys.argv[1].endswith((".root")):
  print("Error! Input file must end in .root!\nExiting!")
  sys.exit(1)
inp_filename = sys.argv[1]

if not sys.argv[2].endswith((".root")):
  print("Error! Output file must end in .root!\nExiting!")
  sys.exit(1)
out_filename = sys.argv[2]

########################
##Load 2D Cluster File##
########################
pixels,image_info = io_utils.load_cluster_file(inp_filename) #Dicts of pixel and image columns
n_2d_clusters = len(np.unique(pixels["pix_label2D"])) #How many clusters there are
n_frames = len(image_info["img_frameNum"]) #How many frames there are
print(f"There are {n_2d_clusters} clusters across {n_frames} frames")

####################
##Group by Z stack##
####################
#This generates a list of lists, i.e. [[frame numbers in stack 1],[frame numbers in stack 2],...]
#Currently there is no check that there are not gaps in the stack when generating this list
stack_frame_nums = {}
for frameNum,img_x_um,img_y_um in zip(image_info["img_frameNum"],image_info["img_x_um"],image_info["img_y_um"]):
  if (img_x_um,img_y_um) not in stack_frame_nums:
    stack_frame_nums[(img_x_um,img_y_um)] = []
  stack_frame_nums[(img_x_um,img_y_um)].append(frameNum)
  
#We make sure the individual frames within each stack are sorted by increasing frame number
img_zs_um = dict(zip(image_info["img_frameNum"],image_info["img_z_um"]))
for frame_nums in stack_frame_nums.values():
  frame_nums.sort(key=lambda frameNum: img_zs_um[frameNum])

############################################
##Step through stacks, forming 3D clusters##
############################################
pixels["pix_label3D"] = cluster_3d_utils.get_3d_clusters(pixels,image_info,stack_frame_nums)
print(f"Reduced {n_2d_clusters} 2D clusters to {len(np.unique(pixels['pix_label3D']))} 3D clusters")

#Write
io_utils.write_3d_clusters(out_filename,pixels,image_info)