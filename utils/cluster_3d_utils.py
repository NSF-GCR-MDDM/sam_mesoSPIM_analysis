import numpy as np
import tqdm


def get_3d_clusters(pixels,image_info,stack_lists):
  next_global_cluster_id = 1
  merged_into = {} #If we need to re-label 3D clusters, this keeps a map of that
  twoD_to_3D = {} #map of 2D cluster label to 3D cluster label it was assigned

  #Look up each frame's image size by frame number
  frame_shapes = {}
  for frameNum,nRows,nCols in zip(image_info["img_frameNum"],image_info["img_nRows"],image_info["img_nCols"]):
    frame_shapes[frameNum] = (nRows,nCols)

  #We iterate over all the frames in each individual stack
  for frame_nums in stack_lists.values():

    #Step through the frames in this stack
    for iframe,frame_num in enumerate(tqdm.tqdm(frame_nums)):
      if iframe==0:
        prev_img = np.zeros(frame_shapes[frame_num],dtype=int)
      current_img = np.zeros_like(prev_img)

      #Grab the pixels of this frame. Pixels are written in frame order, so each frame is one block
      frame_num_cast = pixels["pix_frameNum"].dtype.type(frame_num)
      start = np.searchsorted(pixels["pix_frameNum"],frame_num_cast,side="left")
      end = np.searchsorted(pixels["pix_frameNum"],frame_num_cast,side="right")
      frame_labels = pixels["pix_label2D"][start:end]
      frame_rows = pixels["pix_y"][start:end]
      frame_cols = pixels["pix_x"][start:end]

      #Sort this frame's pixels by 2D label, so each cluster's pixels are one block
      order = np.argsort(frame_labels,kind="stable")
      frame_labels = frame_labels[order]
      frame_rows = frame_rows[order]
      frame_cols = frame_cols[order]
      cluster_labels,cluster_starts,cluster_nPixels = np.unique(frame_labels,return_index=True,return_counts=True)

      #Step through clusters
      for label,cluster_start,cluster_nPix in zip(cluster_labels,cluster_starts,cluster_nPixels):
        rows = frame_rows[cluster_start:cluster_start+cluster_nPix]
        cols = frame_cols[cluster_start:cluster_start+cluster_nPix]

        #See if there are any overlaps
        overlaps = prev_img[rows,cols]

        #Get the labels of the overlaps
        overlap_labels = overlaps[overlaps>0]
        unique_labels = np.unique(overlap_labels)

        #New cluster
        if len(unique_labels)==0:
          cluster_id = next_global_cluster_id
          next_global_cluster_id+=1

        #Overlaps with one cluster
        elif len(unique_labels)==1:
          cluster_id = unique_labels[0]

        #Overlaps more than one existing cluster
        else:
          cluster_id = unique_labels[0]

          #Merge older clusters
          for key in unique_labels[1:]:
            merged_into[key] = cluster_id

            #Update labels in prev image and current image
            prev_img[prev_img==key] = cluster_id
            current_img[current_img==key] = cluster_id #Fix any mislabeld in current immage

        twoD_to_3D[label] = cluster_id

        #Update the current image
        current_img[rows,cols] = cluster_id

      prev_img = current_img

  #Follow the merges, so each 2D cluster gets the 3D cluster it ended up in
  n_2d_clusters = len(np.unique(pixels["pix_label2D"]))
  label3D_of_2D = np.zeros(n_2d_clusters,dtype=np.int32)
  for label,cluster_id in twoD_to_3D.items():
    while cluster_id in merged_into:
      cluster_id = merged_into[cluster_id]
    label3D_of_2D[label] = cluster_id

  #Renumber 3D labels consecutively from 0, like the 2D labels
  _,label3D_of_2D = np.unique(label3D_of_2D,return_inverse=True)

  #Each pixel gets the 3D label of its 2D cluster
  pix_label3D = label3D_of_2D[pixels["pix_label2D"]].astype(np.int32)
  return pix_label3D

def get_stacked_3d_clusters(pixels,stack_lists):
  #In stacked mode every frame in a stack has the same clusters, so each stacked cluster is one 3D cluster.
  #Its 3D label is its label within the frame, plus an offset so labels are unique across stacks
  pix_label3D = np.full(len(pixels["pix_label2D"]),-1,dtype=np.int32)
  nClusters = 0
  for frame_nums in stack_lists.values():
    nStackClusters = 0
    for frame_num in frame_nums:
      #Grab the pixels of this frame. Pixels are written in frame order, so each frame is one block
      start = np.searchsorted(pixels["pix_frameNum"],frame_num,side="left")
      end = np.searchsorted(pixels["pix_frameNum"],frame_num,side="right")
      frame_labels = pixels["pix_label2D"][start:end]
      if len(frame_labels)==0:
        continue

      #2D labels are consecutive within a frame, so subtracting the smallest gives each cluster's label within the frame
      cluster_labels = frame_labels-frame_labels.min()
      pix_label3D[start:end] = cluster_labels+nClusters
      nStackClusters = cluster_labels.max()+1

    nClusters += nStackClusters
  return pix_label3D