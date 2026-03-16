#Generic script for analyzing mesospim data
#General approach--step through images one at a time
#   0. Subtract if dark folder provided
#   1. Estimate background - via median filter + gaussian blur
#   2. Hysteresis threshold to get signal regions
#   3. DBSCAN to form clusters, dilate
#   4. Mask regions - calculate noise parameters
#   5. Blur background, interpolate background in clustered regions
#   6. Create output tree of clusters in this slice
#   7. Next code - 3D combination of clusters
import argparse

#Process line arguments
parser = argparse.ArgumentParser(description="General 2D analysis of mesoSPIM images")
parser.add_argument("inputFilename", help="HDF5 file containing /data branch",required=True)
parser.add_argument("--darkFolder", type=str, default=None,help="Path to folder containing dark frames")
parser.add_argument("--startImage", type=int, default=0, help="First image to process")
parser.add_argument("--endImage", type=int, default=-1, help="Last image to process")
parser.add_argument("--outputFile", type=str, default=None, help="Output filename")
args = parser.parse_args()