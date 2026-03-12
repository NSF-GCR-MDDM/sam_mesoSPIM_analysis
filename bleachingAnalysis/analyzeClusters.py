import matplotlib.pyplot as plt
import numpy as np
import h5py
import sys
import os
import uproot as up
import pandas as pd

padding=25
geom_cuts = f"stacked_centroid_x > {padding} & stacked_centroid_x < {2304-padding} & stacked_centroid_y > {padding} & stacked_centroid_y < {4096-padding}"
stacked_integral_cut = "stacked_integral > 400"
i0_cut = "I0 > 0"

clusterFilepath = "outputs"
clusterFilenames = [os.path.join(clusterFilepath,i) for i in os.listdir(clusterFilepath) if i.startswith("cluster_analysis")]
clusterFilenames.sort()

intensities = [int(i.split("_")[-1][0:3]) for i in clusterFilenames]

dfs = []
for i,clusterFilename in enumerate(clusterFilenames):
  with up.open(clusterFilename) as f:
    tree = f["clusters"]
    df = tree.arrays(
      ["stacked_centroid_x", "stacked_centroid_y", "stacked_integral", "I0"],
      library="pd"
    )
    df["intensity"] = intensities[i]
    dfs.append(df)

#Data quality cuts
cut_string = f"({geom_cuts}) & ({stacked_integral_cut}) & ({i0_cut})"
for i,df in enumerate(dfs):
  dfs[i] = df.query(cut_string)


#Plot dI vs I curves for each intensity