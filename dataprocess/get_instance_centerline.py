import os
import cv2
import glob
import numpy as np
import tifffile
from natsort import natsorted
from skimage.morphology import skeletonize

if __name__ == '__main__':
    FilesPath = natsorted(glob.glob("E:/03_TestData/LifespanData/DataTest/VIS/20261103_output_revised/All/H2_3700_5949/masks/*.png"))
    # FilesPath = natsorted(glob.glob("E:/03_TestData/LifespanData/DataTest/ISDataset/Data/All/Batch/test/test/masks/*.png"))

    for iFilePath in FilesPath:
        print(iFilePath)
        # image = tifffile.imread(iFilePath)
        image = cv2.imread(iFilePath)
        image = image[:, :, 0]
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        centerline = np.zeros(image.shape)
        print(image.max())
        for inst in range(0, image.max() + 1):
            lbl = np.zeros(image.shape)
            lbl[image == inst] = 1
            cl = skeletonize(lbl, method="lee")
            cl[cl > 0] = 1
            centerline = centerline + cl * inst
        cv2.imwrite(iFilePath.replace("masks", "centerlines"), centerline)
