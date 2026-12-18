import numpy as np
import tqdm
from utils.img_utils import get_clustered_connected_pixels
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def dilate_clusters_in_z(frame_info,frame_stack_dict,z_dilation_setting,z_dilation_distance_um):
  #Extend clusters in z past their ends: a 2D cluster with no pixel clustered in the previous frame starts a run, and its pixels are added
  #to the frames within the dilation distance before it. One with no pixel clustered in the next frame ends a run, and its pixels are added
  #to the frames within the distance after it. Clusters that continue on a side add nothing on that side
  print("Dilating clusters in z")
  eps = 1e-6 #to deal with float precision when grouping frames by deltaZ

  #Loop over stacks
  for stack in frame_stack_dict.values():
    print("On next stack")
    #z of each frame in this stack, sorted since the stack is sorted
    stack_zs = np.array([frame_info[frameNum].img_z for frameNum in stack])
    nFrames = len(stack)

    #Pixels to add to each frame of the stack
    added_coords = [[] for __ in range(nFrames)]

    #Reused image for checking which of this frame's pixels are clustered in a neighboring frame
    other_mask = np.zeros((frame_info[stack[0]].nRows,frame_info[stack[0]].nCols),dtype=bool)

    #Loop over frames in the stack
    for iframe,frameNum in enumerate(tqdm.tqdm(stack)):
      coords = frame_info[frameNum].coords
      labels = frame_info[frameNum].labels
      if len(coords)==0:
        continue
      nLabels = labels.max()+1

      #Frames this frame's starting clusters spread back to, and its ending clusters spread forward to. The stack is sorted by z, so these are slices of it
      if z_dilation_setting=="neighbor":
        start,end = max(0,iframe-1),min(nFrames,iframe+2)
      else:
        #First and one-past-last frames within the dilation distance. Small tolerance for float rounding
        start = np.searchsorted(stack_zs,stack_zs[iframe]-z_dilation_distance_um-eps,side="left")
        end = np.searchsorted(stack_zs,stack_zs[iframe]+z_dilation_distance_um+eps,side="right")

      #Clusters starting a run: none of their pixels clustered in the previous frame
      if iframe==0:
        starts_run = np.ones(nLabels,dtype=bool)
      else:
        prev_coords = frame_info[stack[iframe-1]].coords
        other_mask[prev_coords[:,0],prev_coords[:,1]] = True
        starts_run = np.bincount(labels[other_mask[coords[:,0],coords[:,1]]],minlength=nLabels)==0
        other_mask[prev_coords[:,0],prev_coords[:,1]] = False

      #Clusters ending a run: none of their pixels clustered in the next frame
      if iframe==nFrames-1:
        ends_run = np.ones(nLabels,dtype=bool)
      else:
        next_coords = frame_info[stack[iframe+1]].coords
        other_mask[next_coords[:,0],next_coords[:,1]] = True
        ends_run = np.bincount(labels[other_mask[coords[:,0],coords[:,1]]],minlength=nLabels)==0
        other_mask[next_coords[:,0],next_coords[:,1]] = False

      #Spread starting clusters back and ending clusters forward
      start_coords = coords[starts_run[labels]]
      end_coords = coords[ends_run[labels]]
      for otherFrame in range(start,iframe):
        added_coords[otherFrame].append(start_coords)
      for otherFrame in range(iframe+1,end):
        added_coords[otherFrame].append(end_coords)

    #Add the spread pixels to each frame and recluster. Clusters connected through added pixels merge into one
    for iframe,frameNum in enumerate(tqdm.tqdm(stack)):
      if len(added_coords[iframe])==0:
        continue
      frame = frame_info[frameNum]
      combined_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
      combined_mask[frame.coords[:,0],frame.coords[:,1]] = True
      for coords in added_coords[iframe]:
        combined_mask[coords[:,0],coords[:,1]] = True
      frame.coords,frame.labels = get_clustered_connected_pixels(combined_mask)

  return frame_info

def close_clusters_in_z(frame_info,frame_stack_dict,z_closing_distance_um):
  #Fill gaps in z: a pixel is added to a frame if it's clustered in some frame within z_closing_distance_um before it
  #and in some frame within z_closing_distance_um after it. Bridges clusters that drop out for a few frames (e.g. blinking dots)
  #without extending them past their first and last detected frames
  print("Closing clusters in z")
  eps = 1e-6 #to deal with float precision when grouping frames by deltaZ

  #Save original coords so pixels added to one frame don't spread to further frames
  original_coords = {}
  for frameNum,frame in frame_info.items():
    original_coords[frameNum] = frame.coords.copy()

  #Loop over stacks
  for stack in frame_stack_dict.values():
    print("On next stack")
    #z of each frame in this stack, sorted since the stack is sorted
    stack_zs = np.array([frame_info[frameNum].img_z for frameNum in stack])

    #Loop over frames in the stack
    for iframe,frameNum in enumerate(tqdm.tqdm(stack)):
      frame = frame_info[frameNum]

      #First and one-past-last frames within the closing distance. Small tolerance for float rounding
      start = np.searchsorted(stack_zs,stack_zs[iframe]-z_closing_distance_um-eps,side="left")
      end = np.searchsorted(stack_zs,stack_zs[iframe]+z_closing_distance_um+eps,side="right")

      #Pixels clustered in this frame or a frame before it within the distance, and in this frame or a frame after it
      before_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
      for closingFrameNum in stack[start:iframe+1]:
        closing_coords = original_coords[closingFrameNum]
        before_mask[closing_coords[:,0],closing_coords[:,1]] = True
      after_mask = np.zeros((frame.nRows,frame.nCols),dtype=bool)
      for closingFrameNum in stack[iframe:end]:
        closing_coords = original_coords[closingFrameNum]
        after_mask[closing_coords[:,0],closing_coords[:,1]] = True

      #Cluster the closed pixels. This frame's own pixels are in both masks, so they're always kept
      frame.coords,frame.labels = get_clustered_connected_pixels(before_mask&after_mask)

  return frame_info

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
  #2D labels are consecutive from 0 (see build_output_columns), so the number of 2D clusters is the largest label + 1
  n_2d_clusters = int(pixels["pix_label2D"].max())+1 if len(pixels["pix_label2D"])>0 else 0
  label3D_of_2D = np.zeros(n_2d_clusters,dtype=np.int32)
  for label,cluster_id in twoD_to_3D.items():
    while cluster_id in merged_into:
      cluster_id = merged_into[cluster_id]
    label3D_of_2D[label] = cluster_id

  #Renumber 3D labels consecutively from 0, like the 2D labels. Cast to int32, so the per-pixel lookup below is int32 too
  _,label3D_of_2D = np.unique(label3D_of_2D,return_inverse=True)
  label3D_of_2D = label3D_of_2D.astype(np.int32)

  #Each pixel gets the 3D label of its 2D cluster
  pix_label3D = label3D_of_2D[pixels["pix_label2D"]]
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

def link_clusters_in_z(frame_info,frame_stack_dict,z_link_distance_um):
  #Link 2D clusters into 3D events: two clusters are linked if they share a pixel and their frames are adjacent or within
  #z_link_distance_um of each other in the same stack (0 links adjacent frames only). Linked clusters form one event. Events made
  #of a single 2D cluster have no support in any other frame and are dropped as noise. With 0, this matches the old neighboring-frame filter
  #Each pixel is only linked to the last earlier frame it was clustered in. If two frames within the distance share a pixel,
  #every frame between them that has the pixel is closer still, so the chain of these links joins them into the same event
  print("Linking clusters in z and dropping unlinked clusters")
  eps = 1e-6 #to deal with float precision when grouping frames by deltaZ

  #Number each 2D cluster across all frames: node = offset of its frame + its label
  frameNums = list(frame_info.keys())
  node_offset = {}
  nNodes = 0
  for frameNum in frameNums:
    node_offset[frameNum] = nNodes
    if len(frame_info[frameNum].labels)>0:
      nNodes += int(frame_info[frameNum].labels.max())+1

  #Linked pairs of nodes
  edges_a = []
  edges_b = []

  #Loop over stacks
  for stack in frame_stack_dict.values():
    print("On next stack")
    #z of each frame in this stack, sorted since the stack is sorted
    stack_zs = np.array([frame_info[frameNum].img_z for frameNum in stack])

    #For each pixel, the last earlier frame (index in the stack) it was clustered in and its node there. -1 is never
    nRows,nCols = frame_info[stack[0]].nRows,frame_info[stack[0]].nCols
    last_frame = np.full((nRows,nCols),-1,dtype=np.int64)
    last_node = np.full((nRows,nCols),-1,dtype=np.int64)

    #Loop over frames in the stack
    for iframe,frameNum in enumerate(tqdm.tqdm(stack)):
      coords = frame_info[frameNum].coords
      if len(coords)==0:
        continue
      nodes = node_offset[frameNum]+frame_info[frameNum].labels.astype(np.int64)

      #Pixels clustered before, in the previous frame or within the link distance
      prev_frame = last_frame[coords[:,0],coords[:,1]]
      prev_node = last_node[coords[:,0],coords[:,1]]
      seen = prev_frame>=0
      linked = np.zeros(len(coords),dtype=bool)
      linked[seen] = (prev_frame[seen]==iframe-1) | (stack_zs[iframe]-stack_zs[prev_frame[seen]]<=z_link_distance_um+eps)

      #Unique pairs of (this frame's node, earlier node) that share a pixel
      pairs = np.unique(np.column_stack((nodes[linked],prev_node[linked])),axis=0)
      edges_a.append(pairs[:,0])
      edges_b.append(pairs[:,1])

      #This frame is now the last frame for its pixels
      last_frame[coords[:,0],coords[:,1]] = iframe
      last_node[coords[:,0],coords[:,1]] = nodes

  #Events: connected groups of linked nodes. Events with one node are unlinked
  edges_a = np.concatenate(edges_a) if len(edges_a)>0 else np.empty(0,dtype=np.int64)
  edges_b = np.concatenate(edges_b) if len(edges_b)>0 else np.empty(0,dtype=np.int64)
  graph = coo_matrix((np.ones(len(edges_a),dtype=np.int8),(edges_a,edges_b)),shape=(nNodes,nNodes))
  __,event_of_node = connected_components(graph,directed=False)
  unlinked = np.bincount(event_of_node,minlength=event_of_node.max()+1 if nNodes>0 else 0)[event_of_node]==1

  #Remove unlinked clusters from each frame
  nRemoved = 0
  for frameNum in frameNums:
    frame = frame_info[frameNum]
    if len(frame.labels)==0:
      continue
    drop = unlinked[node_offset[frameNum]+frame.labels]
    nRemoved += len(np.unique(frame.labels[drop]))
    frame.coords = frame.coords[~drop]
    frame.labels = frame.labels[~drop]

  print(f"Removed {nRemoved} clusters not linked to a cluster within {z_link_distance_um} um")
  return frame_info