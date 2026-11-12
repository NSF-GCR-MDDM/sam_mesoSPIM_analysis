import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial import ConvexHull

class Cluster3D:
  def __init__(self,label):
    self.label = label

    self.xs_um = []
    self.ys_um = []
    self.zs_um = []
    self.intensities = []
    self.pix_frameNums = []

    self.pixel_size_um = None    
    self.z_step_um = None

    #Calculated properties
    self.x_size_um = None
    self.y_size_um = None
    self.z_size_um = None

    self.center_x_um = None
    self.center_y_um = None
    self.center_z_um = None

    self.length_um = None
    self.volume_um3 = None
    self.integral = None
    self.peak = None

    #constituent 2D track properties
    self.twoD_lengths_um = []
    self.twoD_sizes_um2 = []
    self.twoD_integrals = []
    self.twoD_peaks = []
    self.twoD_relative_zs_um = []
    self.twoD_residual_stdev_estimates = []

def get_3d_clusters(twoD_cluster_dict,stack_frame_nums):
  clusters_dict = {}
  next_global_cluster_id = 1

  #Step through Z-stacks
  for frame_nums in stack_frame_nums.values():
    #z step of this stack, from the spacing of its frames
    stack_zs = np.array([twoD_cluster_dict[frame_num].img_z for frame_num in frame_nums])
    stack_z_step_um = np.median(np.diff(stack_zs)) if len(stack_zs)>1 else 0

    #Step through frames in each z-stack
    for iframe,frame_num in enumerate(frame_nums):
      frame = twoD_cluster_dict[frame_num]
      if iframe==0:
        prev_img = np.zeros((frame.nRows,frame.nCols),dtype=int)
      current_img = np.zeros_like(prev_img)
      
      #Step through clusters
      for i,label in enumerate(frame.cluster_labels):
        cluster_mask = (frame.labels==label)
        cluster_coords = frame.coords[cluster_mask]
        cluster_intensities = frame.intensities[cluster_mask]

        #Convert to global coords
        xs_um = cluster_coords[:,1]*frame.pixel_size_um + frame.img_x
        ys_um = cluster_coords[:,0]*frame.pixel_size_um + frame.img_y
        zs_um = np.full(len(cluster_coords),frame.img_z,dtype=np.float32)

        #See if there are any overlaps
        rows = cluster_coords[:,0]
        cols = cluster_coords[:,1]
        overlaps = prev_img[rows,cols]

        #Get the labels of the overlaps
        overlap_labels = overlaps[overlaps>0]
        unique_labels = np.unique(overlap_labels)

        #New cluster
        if len(unique_labels)==0:
          cluster_id = next_global_cluster_id
          clusters_dict[cluster_id] = Cluster3D(cluster_id)
          clusters_dict[cluster_id].pixel_size_um = frame.pixel_size_um          
          clusters_dict[cluster_id].z_step_um = stack_z_step_um

          next_global_cluster_id+=1
  
        #Overlaps with one cluster
        elif len(unique_labels)==1:
          cluster_id = unique_labels[0]
          
        #Overlaps more than one existing cluster
        else:
          cluster_id = unique_labels[0]
          
          #Merge older clusters
          for key in unique_labels[1:]:
            old_cluster = clusters_dict[key]
            clusters_dict[cluster_id].xs_um.extend(old_cluster.xs_um)
            clusters_dict[cluster_id].ys_um.extend(old_cluster.ys_um)
            clusters_dict[cluster_id].zs_um.extend(old_cluster.zs_um)
            clusters_dict[cluster_id].intensities.extend(old_cluster.intensities)
            clusters_dict[cluster_id].pix_frameNums.extend(old_cluster.pix_frameNums)

            # Merge constituent 2D information
            clusters_dict[cluster_id].twoD_lengths_um.extend(old_cluster.twoD_lengths_um)
            clusters_dict[cluster_id].twoD_sizes_um2.extend(old_cluster.twoD_sizes_um2)
            clusters_dict[cluster_id].twoD_integrals.extend(old_cluster.twoD_integrals)
            clusters_dict[cluster_id].twoD_peaks.extend(old_cluster.twoD_peaks)
            clusters_dict[cluster_id].twoD_relative_zs_um.extend(old_cluster.twoD_relative_zs_um)
            clusters_dict[cluster_id].twoD_residual_stdev_estimates.extend(old_cluster.twoD_residual_stdev_estimates)

            #Update labels in prev image and current image
            prev_img[prev_img==key] = cluster_id
            current_img[current_img==key] = cluster_id #Fix any mislabeld in current immage

            #Remove old cluster
            clusters_dict.pop(key,"None")

        #Add new cluster - 3D
        clusters_dict[cluster_id].xs_um.append(xs_um)
        clusters_dict[cluster_id].ys_um.append(ys_um)
        clusters_dict[cluster_id].zs_um.append(zs_um)
        clusters_dict[cluster_id].intensities.append(cluster_intensities)
        clusters_dict[cluster_id].pix_frameNums.append(np.full(len(cluster_coords),frame.frameNum,dtype=int))

        #Add new cluster - 2D
        clusters_dict[cluster_id].twoD_lengths_um.append(frame.cluster_lengths_um[i])
        clusters_dict[cluster_id].twoD_sizes_um2.append(frame.cluster_sizes_um2[i])
        clusters_dict[cluster_id].twoD_integrals.append(frame.cluster_integrals[i])
        clusters_dict[cluster_id].twoD_peaks.append(frame.cluster_peaks[i])
        clusters_dict[cluster_id].twoD_relative_zs_um.append(frame.img_z)
        clusters_dict[cluster_id].twoD_residual_stdev_estimates.append(frame.residual_stdev_estimate)

        #Update the current image
        current_img[rows,cols] = cluster_id

      prev_img = current_img
  
  #Flatten the per-slice arrays of each cluster
  for cluster in clusters_dict.values():
    cluster.xs_um = np.concatenate(cluster.xs_um)
    cluster.ys_um = np.concatenate(cluster.ys_um)
    cluster.zs_um = np.concatenate(cluster.zs_um)
    cluster.intensities = np.concatenate(cluster.intensities)
    cluster.pix_frameNums = np.concatenate(cluster.pix_frameNums)

  return clusters_dict

def sort_2d_clusters_and_make_z_relative(cluster):
  order = np.argsort(cluster.twoD_relative_zs_um)

  cluster.twoD_relative_zs_um = np.asarray(cluster.twoD_relative_zs_um)[order]
  cluster.twoD_lengths_um = np.asarray(cluster.twoD_lengths_um)[order]
  cluster.twoD_sizes_um2 = np.asarray(cluster.twoD_sizes_um2)[order]
  cluster.twoD_integrals = np.asarray(cluster.twoD_integrals)[order]
  cluster.twoD_peaks = np.asarray(cluster.twoD_peaks)[order]
  cluster.twoD_residual_stdev_estimates = np.asarray(cluster.twoD_residual_stdev_estimates)[order]

  cluster.twoD_relative_zs_um -= cluster.twoD_relative_zs_um[0]

def calc_cluster_properties(cluster,reject_threshold_sigma=1):
  #Keep only points above threshold for geometric calculations
  residual_stdev = np.mean(cluster.twoD_residual_stdev_estimates)
  keep = cluster.intensities > reject_threshold_sigma*residual_stdev
  coords = np.column_stack((
    cluster.xs_um[keep],
    cluster.ys_um[keep],
    cluster.zs_um[keep]
  ))

  #Calculate track length
  if len(coords)>1:
    if len(coords)>4:
      hull = ConvexHull(coords,qhull_options="QJ")
      hull_coords = coords[hull.vertices]
    else:
      hull_coords = coords

    cluster.length_um = np.max(pdist(hull_coords))
  else:
    cluster.length_um = 0

  #Calculate track volume
  z_step_um = cluster.z_step_um
  cluster.volume_um3 = len(coords)*cluster.pixel_size_um**2 * z_step_um

  #Calculate track peak
  if len(cluster.intensities)>0:
    cluster.peak = np.max(cluster.intensities)
  else:
    cluster.peak = 0

  #Calculate track intensity
  cluster.integral = np.sum(cluster.intensities)

  #Weighted center x,y,z
  if len(coords)>0:
    weights = cluster.intensities[keep]

    cluster.center_x_um = np.average(coords[:,0],weights=weights)
    cluster.center_y_um = np.average(coords[:,1],weights=weights)
    cluster.center_z_um = np.average(coords[:,2],weights=weights)

    #Shape x,y,z
    cluster.x_size_um = np.ptp(coords[:,0]) + cluster.pixel_size_um
    cluster.y_size_um = np.ptp(coords[:,1]) + cluster.pixel_size_um
    cluster.z_size_um = np.ptp(coords[:,2]) + z_step_um
  else:
    cluster.center_x_um = np.nan
    cluster.center_y_um = np.nan
    cluster.center_z_um = np.nan

    cluster.x_size_um = 0
    cluster.y_size_um = 0
    cluster.z_size_um = 0
