import os
import cv2
import glob
import numpy as np
from natsort import natsorted
from scipy import ndimage, spatial
import tifffile

def compute_euclidean_distance_map(segmentation, centerline):
	seg = np.array(segmentation, dtype=np.bool_)
	cen = np.array(centerline, dtype=np.bool_)
	map = ndimage.distance_transform_edt(np.logical_not(cen))

	map_max = np.max(map[seg > 0])
	map /= map_max
	map[seg == 0] = 1
	# map = np.log2(map, out=np.zeros_like(map), where=(map!=0))
	map_min = np.min(map)
	map[cen>0] = map_min
	map -= np.min(map)
	map /= np.max(map)
	return map

if __name__ == '__main__':
	FilesPath = natsorted(glob.glob("E:/03_TestData/LifespanData/DataTest/ISDataset/20260706_All/masks/*.png"))
	# FilesPath = natsorted(glob.glob("E:/03_TestData/LifespanData/DataTest/ISDataset/Data/All/Batch///masks/*.png"))
	print(len(FilesPath))
	for iFilePath in FilesPath:
		print(iFilePath)
		SegImage = cv2.imread(iFilePath)
		SegImage = cv2.cvtColor(SegImage, cv2.COLOR_BGR2GRAY)

		Centerline = cv2.imread(iFilePath.replace('masks', 'centerlines'))
		Centerline = cv2.cvtColor(Centerline, cv2.COLOR_BGR2GRAY)
		MapImage = np.zeros(SegImage.shape)
		print(SegImage.max())
		for i in range(1, SegImage.max() + 1):
			SegImageTemp = np.zeros(SegImage.shape)
			SegImageTemp[SegImage == i] = 1
			CenterlineTemp = np.zeros(Centerline.shape)
			CenterlineTemp[(SegImage == i) & (Centerline == i)] = 1
			Temp = np.array([MapImage, abs(1 - compute_euclidean_distance_map(SegImageTemp, CenterlineTemp))])
			MapImage = Temp.max(axis=0)
		MapImage = MapImage.astype(np.float32)
		tifffile.imwrite(iFilePath.replace('masks', 'maps'), np.float32(MapImage))