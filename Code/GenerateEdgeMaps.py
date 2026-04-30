import cv2 as cv
import numpy as np
import pandas as pd
from tqdm import tqdm

file_names = pd.read_csv("./datasets/stuff_annotations_trainval2017/annotations/deprecated-challenge2017/val-ids.txt", header=None)
file_names = file_names.to_numpy()
file_names = file_names.flatten()

for file in tqdm(file_names[:500]):
    orig_image = cv.imread(f"./datasets/val2017/{file:012d}.jpg")
    orig_image = cv.cvtColor(orig_image, cv.COLOR_BGR2GRAY)     # convert to grayscale for sobel
    sobel_image = cv.Sobel(src=orig_image, ddepth=cv.CV_64F, dx=1, dy=1, ksize=5)
    #binary_image = cv.adaptiveThreshold(sobel_image,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY,11,2)       # convert to binary white or black
    cv.imwrite(f"./datasets/coco2017_generated_edge_maps_sobel_grayscale/{file:012d}.png", sobel_image)

    #cv.imshow("edges", binary_image)
    #cv.waitKey(0)
    #cv.destroyAllWindows()