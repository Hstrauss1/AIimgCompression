from ultralytics import YOLO
import cv2 as cv
import numpy as np
import pandas as pd
from tqdm import tqdm
import math

model = YOLO("yolo11m-seg.pt")

print(f"Number of possible classes that can be recognized: {len(model.names)}")
# color pallet for segmentation map, note: we will be using semantic segmentation as that is what control net expects
# would need a different version of control net to handle instance segmentation
COCO_CATEGORIES = [
    {"color": [220, 20, 60], "isthing": 1, "id": 1, "name": "person"},
    {"color": [119, 11, 32], "isthing": 1, "id": 2, "name": "bicycle"},
    {"color": [0, 0, 142], "isthing": 1, "id": 3, "name": "car"},
    {"color": [0, 0, 230], "isthing": 1, "id": 4, "name": "motorcycle"},
    {"color": [106, 0, 228], "isthing": 1, "id": 5, "name": "airplane"},
    {"color": [0, 60, 100], "isthing": 1, "id": 6, "name": "bus"},
    {"color": [0, 80, 100], "isthing": 1, "id": 7, "name": "train"},
    {"color": [0, 0, 70], "isthing": 1, "id": 8, "name": "truck"},
    {"color": [0, 0, 192], "isthing": 1, "id": 9, "name": "boat"},
    {"color": [250, 170, 30], "isthing": 1, "id": 10, "name": "traffic light"},
    {"color": [100, 170, 30], "isthing": 1, "id": 11, "name": "fire hydrant"},
    {"color": [220, 220, 0], "isthing": 1, "id": 13, "name": "stop sign"},
    {"color": [175, 116, 175], "isthing": 1, "id": 14, "name": "parking meter"},
    {"color": [250, 0, 30], "isthing": 1, "id": 15, "name": "bench"},
    {"color": [165, 42, 42], "isthing": 1, "id": 16, "name": "bird"},
    {"color": [255, 77, 255], "isthing": 1, "id": 17, "name": "cat"},
    {"color": [0, 226, 252], "isthing": 1, "id": 18, "name": "dog"},
    {"color": [182, 182, 255], "isthing": 1, "id": 19, "name": "horse"},
    {"color": [0, 82, 0], "isthing": 1, "id": 20, "name": "sheep"},
    {"color": [120, 166, 157], "isthing": 1, "id": 21, "name": "cow"},
    {"color": [110, 76, 0], "isthing": 1, "id": 22, "name": "elephant"},
    {"color": [174, 57, 255], "isthing": 1, "id": 23, "name": "bear"},
    {"color": [199, 100, 0], "isthing": 1, "id": 24, "name": "zebra"},
    {"color": [72, 0, 118], "isthing": 1, "id": 25, "name": "giraffe"},
    {"color": [255, 179, 240], "isthing": 1, "id": 27, "name": "backpack"},
    {"color": [0, 125, 92], "isthing": 1, "id": 28, "name": "umbrella"},
    {"color": [209, 0, 151], "isthing": 1, "id": 31, "name": "handbag"},
    {"color": [188, 208, 182], "isthing": 1, "id": 32, "name": "tie"},
    {"color": [0, 220, 176], "isthing": 1, "id": 33, "name": "suitcase"},
    {"color": [255, 99, 164], "isthing": 1, "id": 34, "name": "frisbee"},
    {"color": [92, 0, 73], "isthing": 1, "id": 35, "name": "skis"},
    {"color": [133, 129, 255], "isthing": 1, "id": 36, "name": "snowboard"},
    {"color": [78, 180, 255], "isthing": 1, "id": 37, "name": "sports ball"},
    {"color": [0, 228, 0], "isthing": 1, "id": 38, "name": "kite"},
    {"color": [174, 255, 243], "isthing": 1, "id": 39, "name": "baseball bat"},
    {"color": [45, 89, 255], "isthing": 1, "id": 40, "name": "baseball glove"},
    {"color": [134, 134, 103], "isthing": 1, "id": 41, "name": "skateboard"},
    {"color": [145, 148, 174], "isthing": 1, "id": 42, "name": "surfboard"},
    {"color": [255, 208, 186], "isthing": 1, "id": 43, "name": "tennis racket"},
    {"color": [197, 226, 255], "isthing": 1, "id": 44, "name": "bottle"},
    {"color": [171, 134, 1], "isthing": 1, "id": 46, "name": "wine glass"},
    {"color": [109, 63, 54], "isthing": 1, "id": 47, "name": "cup"},
    {"color": [207, 138, 255], "isthing": 1, "id": 48, "name": "fork"},
    {"color": [151, 0, 95], "isthing": 1, "id": 49, "name": "knife"},
    {"color": [9, 80, 61], "isthing": 1, "id": 50, "name": "spoon"},
    {"color": [84, 105, 51], "isthing": 1, "id": 51, "name": "bowl"},
    {"color": [74, 65, 105], "isthing": 1, "id": 52, "name": "banana"},
    {"color": [166, 196, 102], "isthing": 1, "id": 53, "name": "apple"},
    {"color": [208, 195, 210], "isthing": 1, "id": 54, "name": "sandwich"},
    {"color": [255, 109, 65], "isthing": 1, "id": 55, "name": "orange"},
    {"color": [0, 143, 149], "isthing": 1, "id": 56, "name": "broccoli"},
    {"color": [179, 0, 194], "isthing": 1, "id": 57, "name": "carrot"},
    {"color": [209, 99, 106], "isthing": 1, "id": 58, "name": "hot dog"},
    {"color": [5, 121, 0], "isthing": 1, "id": 59, "name": "pizza"},
    {"color": [227, 255, 205], "isthing": 1, "id": 60, "name": "donut"},
    {"color": [147, 186, 208], "isthing": 1, "id": 61, "name": "cake"},
    {"color": [153, 69, 1], "isthing": 1, "id": 62, "name": "chair"},
    {"color": [3, 95, 161], "isthing": 1, "id": 63, "name": "couch"},
    {"color": [163, 255, 0], "isthing": 1, "id": 64, "name": "potted plant"},
    {"color": [119, 0, 170], "isthing": 1, "id": 65, "name": "bed"},
    {"color": [0, 182, 199], "isthing": 1, "id": 67, "name": "dining table"},
    {"color": [0, 165, 120], "isthing": 1, "id": 70, "name": "toilet"},
    {"color": [183, 130, 88], "isthing": 1, "id": 72, "name": "tv"},
    {"color": [95, 32, 0], "isthing": 1, "id": 73, "name": "laptop"},
    {"color": [130, 114, 135], "isthing": 1, "id": 74, "name": "mouse"},
    {"color": [110, 129, 133], "isthing": 1, "id": 75, "name": "remote"},
    {"color": [166, 74, 118], "isthing": 1, "id": 76, "name": "keyboard"},
    {"color": [219, 142, 185], "isthing": 1, "id": 77, "name": "cell phone"},
    {"color": [79, 210, 114], "isthing": 1, "id": 78, "name": "microwave"},
    {"color": [178, 90, 62], "isthing": 1, "id": 79, "name": "oven"},
    {"color": [65, 70, 15], "isthing": 1, "id": 80, "name": "toaster"},
    {"color": [127, 167, 115], "isthing": 1, "id": 81, "name": "sink"},
    {"color": [59, 105, 106], "isthing": 1, "id": 82, "name": "refrigerator"},
    {"color": [142, 108, 45], "isthing": 1, "id": 84, "name": "book"},
    {"color": [196, 172, 0], "isthing": 1, "id": 85, "name": "clock"},
    {"color": [95, 54, 80], "isthing": 1, "id": 86, "name": "vase"},
    {"color": [128, 76, 255], "isthing": 1, "id": 87, "name": "scissors"},
    {"color": [201, 57, 1], "isthing": 1, "id": 88, "name": "teddy bear"},
    {"color": [246, 0, 122], "isthing": 1, "id": 89, "name": "hair drier"},
    {"color": [191, 162, 208], "isthing": 1, "id": 90, "name": "toothbrush"},
]

color_pallet = {
    "person": [220, 20, 60],
    "bicycle": [119, 11, 32],
    "car": [0, 0, 142],
    "motorcycle": [0, 0, 230],
    "airplane": [106, 0, 228],
    "bus": [0, 60, 100],
    "train": [0, 80, 100],
    "truck": [0, 0, 70],
    "boat": [0, 0, 192],
    "traffic light": [250, 170, 30],
    "fire hydrant": [100, 170, 30],
    "stop sign": [220, 220, 0],
    "parking meter": [175, 116, 175],
    "bench": [250, 0, 30],
    "bird": [165, 42, 42],
    "cat": [255, 77, 255],
    "dog": [0, 226, 252],
    "horse": [182, 182, 255],
    "sheep": [0, 82, 0],
    "cow": [120, 166, 157],
    "elephant": [110, 76, 0],
    "bear": [174, 57, 255],
    "zebra": [199, 100, 0],
    "giraffe": [72, 0, 118],
    "backpack": [255, 179, 240],
    "umbrella": [0, 125, 92],
    "handbag": [209, 0, 151],
    "tie": [188, 208, 182],
    "suitcase": [0, 220, 176],
    "frisbee": [255, 99, 164],
    "skis": [92, 0, 73],
    "snowboard": [133, 129, 255],
    "sports ball": [78, 180, 255],
    "kite": [0, 228, 0],
    "baseball bat": [174, 255, 243],
    "baseball glove": [45, 89, 255],
    "skateboard": [134, 134, 103],
    "surfboard": [145, 148, 174],
    "tennis racket": [255, 208, 186],
    "bottle": [197, 226, 255],
    "wine glass": [171, 134, 1],
    "cup": [109, 63, 54],
    "fork": [207, 138, 255],
    "knife": [151, 0, 95],
    "spoon": [9, 80, 61],
    "bowl": [84, 105, 51],
    "banana": [74, 65, 105],
    "apple": [166, 196, 102],
    "sandwich": [208, 195, 210],
    "orange": [255, 109, 65],
    "broccoli": [0, 143, 149],
    "carrot": [179, 0, 194],
    "hot dog": [209, 99, 106],
    "pizza": [5, 121, 0],
    "donut": [227, 255, 205],
    "cake": [147, 186, 208],
    "chair": [153, 69, 1],
    "couch": [3, 95, 161],
    "potted plant": [163, 255, 0],
    "bed": [119, 0, 170],
    "dining table": [0, 182, 199],
    "toilet": [0, 165, 120],
    "tv": [183, 130, 88],
    "laptop": [95, 32, 0],
    "mouse": [130, 114, 135],
    "remote": [110, 129, 133],
    "keyboard": [166, 74, 118],
    "cell phone": [219, 142, 185],
    "microwave": [79, 210, 114],
    "oven": [178, 90, 62],
    "toaster": [65, 70, 15],
    "sink": [127, 167, 115],
    "refrigerator": [59, 105, 106],
    "book": [142, 108, 45],
    "clock": [196, 172, 0],
    "vase": [95, 54, 80],
    "scissors": [128, 76, 255],
    "teddy bear": [201, 57, 1],
    "hair drier": [246, 0, 122],
    "toothbrush": [191, 162, 208]}

file_names = pd.read_csv("./datasets/stuff_annotations_trainval2017/annotations/deprecated-challenge2017/val-ids.txt", header=None)
file_names = file_names.to_numpy()
file_names = file_names.flatten()

for file in tqdm(file_names[:500]):
    results = model(f"./datasets/val2017/{file:012d}.jpg")

    orig_image = cv.imread(f"./datasets/val2017/{file:012d}.jpg")
    orig_image = cv.cvtColor(orig_image, cv.COLOR_BGR2RGB)

    for result in results:
        if len(result.boxes.cls) > 0:       # make sure something was actually detected
            mask = np.asarray(result.masks.data.cpu())
            #print(mask.shape)
            #print(orig_image.shape)
            padding_x = len(mask[0][0])-len(orig_image[0])
            padding_y = len(mask[0])-len(orig_image)
            mask = mask[:, int(padding_y/2):len(mask[0])-math.ceil(padding_y/2), int(padding_x/2):len(mask[0][0])-math.ceil(padding_x/2)]     # yolo pads image so crop out extra
            #print(mask.shape)
            seg_mask = np.zeros((len(mask[0]), len(mask[0][0]), 3))
            for y in range(len(mask[0])):
                for x in range(len(mask[0][y])):
                    best_class = -1
                    for c in range(len(mask)):
                        if mask[c][y][x] == 1:      # 1 indicates a pixel is in this class
                            best_class = c
                    if best_class == -1:        # if no class (background)
                        pixel_color = [0, 0, 0]     # use black for background
                        #pixel_color = orig_image[y][x]      # use original image for background
                    else:
                        class_id = int(result.boxes.cls[best_class])
                        class_name = model.names[class_id]
                        pixel_color = color_pallet[class_name]
                    seg_mask[y][x] = pixel_color

            """
            print("Real classes")
            for mask, cls_id in zip(result.masks, result.boxes.cls):
                class_id = int(cls_id)
                class_name = model.names[class_id]
                print(class_name)
            """

        else:       # full black image if nothing detected
            print(f"no classes detected at image {file}")       # 6818 should have no classes
            seg_mask = np.zeros((len(orig_image), len(orig_image[0]), 3))
            for y in range(len(seg_mask)):
                for x in range(len(seg_mask[y])):
                    seg_mask[y][x] = [0, 0, 0]

        seg_mask = seg_mask.astype(np.uint8)
        seg_mask = cv.cvtColor(seg_mask, cv.COLOR_RGB2BGR)
        cv.imwrite(f"./datasets/coco2017_generated_seg_masks/{file:012d}.png", seg_mask)

        #img = result.plot(boxes = False, probs = False, conf = False, labels = False)
        # use opencv to display img as the result.plot image is worse
        #cv.imshow("mask", img)
        #cv.waitKey(0)
        #cv.destroyAllWindows()
