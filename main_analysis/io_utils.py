import sys
import h5py
import argparse
import numpy as np

def parseArgs():
  parser = argparse.ArgumentParser(description="General 2D analysis of mesoSPIM images")
  parser.add_argument("input", help="HDF5 filename")
  parser.add_argument("output", help="Output HDF5 filename")
  parser.add_argument("--darkFile", type=str, default=None, help="Dark HDF5 filename")
  parser.add_argument("--startFrame", type=int, default=0, help="Frame to start on")
  parser.add_argument("--endFrame", type=int, default=-1, help="Frame to end on")
  args = parser.parse_args()

  #Get light frames. Don't load into memory as the size can be large. Keep file handle
  inpFile = h5py.File(args.input, "r")
  if "data" not in inpFile:
    print("Error! No 'data' column in h5 file. Exiting!")
    sys.exit()
  images = inpFile["data"]
  nImages = images.shape[0]
  inpFile.close()

  #Get dark frames, store in np array
  if args.darkFile is not None:
    darkFile = h5py.File(args.darkFile, "r")
    if "data" not in darkFile:
      print(f"Error! No 'data' column in dark h5 file {args.darkData}")
      sys.exit()
    darkFile.close()

  startFrame = args.startFrame
  if startFrame < 0:
    startFrame = 0

  endFrame = args.endFrame
  if endFrame > nImages or endFrame==-1:
    endFrame = nImages-1
  if endFrame < startFrame:
    endFrame = startFrame

  return nImages,args.input,args.output,args.darkFile,startFrame,endFrame