import sys
from utils import io_utils, img_utils, cluster_3d_utils

#################
##IO Processing##
#################
if not len(sys.argv)==3:
  print("Error! Usage is \n\tpython 3d_clusterer.py <inpFile> <outFile>")
  print("Where input and output files are .root or .h5 files.\nExiting!")
  sys.exit(1)

if not sys.argv[1].endswith((".root",".h5")):
  print("Error! Input file must end in .root or .h5!\nExiting!")
  sys.exit(1)
inp_filename = sys.argv[1]

if not sys.argv[2].endswith((".root",".h5")):
  print("Error! Output file must end in .root or .h5!\nExiting!")
  sys.exit(1)
out_filename = sys.argv[2]

########################
##Load 2D Cluster File##
########################
twoD_cluster_dict = io_utils.load_cluster_file(inp_filename)
n_2d_clusters = sum(len(frame.cluster_labels) for frame in twoD_cluster_dict.values())
n_frames = len(twoD_cluster_dict)
print(f"There are {n_2d_clusters} clusters across {n_frames} frames")

####################
##Group by Z stack##
####################
stack_frame_nums = img_utils.get_unique_stack_frame_nums(twoD_cluster_dict)

for frame_nums in stack_frame_nums.values():
  frame_nums.sort(key=lambda frameNum: twoD_cluster_dict[frameNum].img_z)

############################################
##Step through stacks, forming 3D clusters##
############################################
threeD_clusters_dict = cluster_3d_utils.get_3d_clusters(twoD_cluster_dict,stack_frame_nums)
print(f"Reduced {n_2d_clusters} 2D clusters to {len(threeD_clusters_dict.keys())} 3D clusters")

#Due to the merging process, the 2D clusters can be potentially out of z-order in the 3D cluster. 
#We sort them and make the Zs relative to the first
for cluster in threeD_clusters_dict.values():
  cluster_3d_utils.sort_2d_clusters_and_make_z_relative(cluster)

#################################
##Calculate 3D track properties##
#################################
for cluster in threeD_clusters_dict.values():
  cluster_3d_utils.calc_cluster_properties(cluster,reject_threshold_sigma=1)

#Write
io_utils.write_3d_clusters(out_filename,threeD_clusters_dict)