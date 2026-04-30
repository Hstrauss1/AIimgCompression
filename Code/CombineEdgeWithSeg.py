import cv2 as cv
import numpy as np
import pandas as pd
from tqdm import tqdm

file_names = pd.read_csv("./datasets/stuff_annotations_trainval2017/annotations/deprecated-challenge2017/val-ids.txt", header=None)
file_names = file_names.to_numpy()
file_names = file_names.flatten()

for file in tqdm(file_names[:500]):
    seg_mask = cv.imread(f"./datasets/coco2017_generated_seg_masks/{file:012d}.png")
    edge_mask = cv.imread(f"./datasets/coco2017_generated_edge_maps/{file:012d}.png")
    combined_mask = cv.add(seg_mask, edge_mask)     # automatically clips values to 255

    """
    cv.imshow("combined", combined_mask)
    cv.waitKey(0)
    cv.destroyAllWindows()
    """

    cv.imwrite(f"./datasets/coco2017_generated_combined_mask_binary/{file:012d}.png", combined_mask)