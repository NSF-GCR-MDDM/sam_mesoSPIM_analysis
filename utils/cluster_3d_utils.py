import numpy as np

class Cluster3D:
  def __init__(self,label):
    self.label = label

    self.xs_um = np.empty((0,),dtype=np.float32)
    self.ys_um = np.empty((0,),dtype=np.float32)
    self.zs_um = np.empty((0,),dtype=np.float32)
    self.intensities = np.empty((0,),dtype=np.float32)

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

def get_3d_clusters(twoD_cluster_dict,stack_frame_nums):
  clusters_dict = {}
  next_global_cluster_id = 1

  #Step through Z-stacks
  for frame_nums in stack_frame_nums.values():
    #Step through frames in each z-stack
    for iframe,frame_num in enumerate(frame_nums):
      frame = twoD_cluster_dict[frame_num]
      if iframe==0:
        prev_img = np.zeros((frame.nRows,frame.nCols),dtype=int)
      current_img = np.zeros_like(prev_img)
      
      #Step through clusters
      for label in frame.cluster_labels:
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
          clusters_dict[cluster_id].xs_um = xs_um
          clusters_dict[cluster_id].ys_um = ys_um
          clusters_dict[cluster_id].zs_um = zs_um
          clusters_dict[cluster_id].intensities = cluster_intensities
          next_global_cluster_id+=1
  
        #Overlaps with one cluster
        elif len(unique_labels)==1:
          cluster_id = unique_labels[0]
          clusters_dict[cluster_id].xs_um = np.concatenate((clusters_dict[cluster_id].xs_um,xs_um))
          clusters_dict[cluster_id].ys_um = np.concatenate((clusters_dict[cluster_id].ys_um,ys_um))
          clusters_dict[cluster_id].zs_um = np.concatenate((clusters_dict[cluster_id].zs_um,zs_um))
          clusters_dict[cluster_id].intensities = np.concatenate((clusters_dict[cluster_id].intensities,cluster_intensities))
          
        #Overlaps more than one existing cluster
        else:
          cluster_id = unique_labels[0] #TODO - re-assign existing cluster ids next of just taking the first
          print("Multi overlap found")
          #Merge older clusters
          for key in unique_labels[1:]:
            clusters_dict[cluster_id].xs_um = np.concatenate((clusters_dict[cluster_id].xs_um,clusters_dict[key].xs_um))
            clusters_dict[cluster_id].ys_um = np.concatenate((clusters_dict[cluster_id].ys_um,clusters_dict[key].ys_um))
            clusters_dict[cluster_id].zs_um = np.concatenate((clusters_dict[cluster_id].zs_um,clusters_dict[key].zs_um))
            clusters_dict[cluster_id].intensities = np.concatenate((clusters_dict[cluster_id].intensities,clusters_dict[key].intensities))

            prev_img[prev_img==key] = cluster_id
            current_img[current_img==key] = cluster_id #Fix any mislabeld in current immage

            clusters_dict.pop(key,"None")
          #Append newer clusters:
          clusters_dict[cluster_id].xs_um = np.concatenate((clusters_dict[cluster_id].xs_um,xs_um))
          clusters_dict[cluster_id].ys_um = np.concatenate((clusters_dict[cluster_id].ys_um,ys_um))
          clusters_dict[cluster_id].zs_um = np.concatenate((clusters_dict[cluster_id].zs_um,zs_um))
          clusters_dict[cluster_id].intensities = np.concatenate((clusters_dict[cluster_id].intensities,cluster_intensities))

        #Update the current image
        current_img[rows,cols] = cluster_id

      prev_img = current_img

  return clusters_dict

