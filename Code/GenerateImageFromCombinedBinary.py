from transformers import AutoImageProcessor, UperNetForSemanticSegmentation
from PIL import Image
import numpy as np
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image
import cv2 as cv
import json
import pandas as pd
from tqdm import tqdm

palette = np.asarray([
    [220, 20, 60],
    [119, 11, 32],
    [0, 0, 142],
    [0, 0, 230],
    [106, 0, 228],
    [0, 60, 100],
    [0, 80, 100],
    [0, 0, 70],
    [0, 0, 192],
    [250, 170, 30],
    [100, 170, 30],
    [220, 220, 0],
    [175, 116, 175],
    [250, 0, 30],
    [165, 42, 42],
    [255, 77, 255],
    [0, 226, 252],
    [182, 182, 255],
    [0, 82, 0],
    [120, 166, 157],
    [110, 76, 0],
    [174, 57, 255],
    [199, 100, 0],
    [72, 0, 118],
    [255, 179, 240],
    [0, 125, 92],
    [209, 0, 151],
    [188, 208, 182],
    [0, 220, 176],
    [255, 99, 164],
    [92, 0, 73],
    [133, 129, 255],
    [78, 180, 255],
    [0, 228, 0],
    [174, 255, 243],
    [45, 89, 255],
    [134, 134, 103],
    [145, 148, 174],
    [255, 208, 186],
    [197, 226, 255],
    [171, 134, 1],
    [109, 63, 54],
    [207, 138, 255],
    [151, 0, 95],
    [9, 80, 61],
    [84, 105, 51],
    [74, 65, 105],
    [166, 196, 102],
    [208, 195, 210],
    [255, 109, 65],
    [0, 143, 149],
    [179, 0, 194],
    [209, 99, 106],
    [5, 121, 0],
    [227, 255, 205],
    [147, 186, 208],
    [153, 69, 1],
    [3, 95, 161],
    [163, 255, 0],
    [119, 0, 170],
    [0, 182, 199],
    [0, 165, 120],
    [183, 130, 88],
    [95, 32, 0],
    [130, 114, 135],
    [110, 129, 133],
    [166, 74, 118],
    [219, 142, 185],
    [79, 210, 114],
    [178, 90, 62],
    [65, 70, 15],
    [127, 167, 115],
    [59, 105, 106],
    [142, 108, 45],
    [196, 172, 0],
    [95, 54, 80],
    [128, 76, 255],
    [201, 57, 1],
    [246, 0, 122],
    [191, 162, 208]])

file_names = pd.read_csv("./datasets/stuff_annotations_trainval2017/annotations/deprecated-challenge2017/val-ids.txt", header=None)
file_names = file_names.to_numpy()
file_names = file_names.flatten()

quality = 6

with open("./datasets/annotations_trainval2017/annotations/captions_val2017.json", "r") as f:
    labels = json.load(f)
captions = {}
for i in labels["annotations"]:
    next_caption = i.get("caption")
    if i["image_id"] in captions:
        captions[i["image_id"]].append(next_caption)
    else:
        captions[i["image_id"]] = [next_caption]

for file in tqdm(file_names[:100]):
    image = load_image(f"./datasets/decomp_both/q{quality}/{file:012d}.png").convert('RGB')

    # all this is for generating segmentation maps, we don't need that as I already generated them with YOLOv11
    """
    image_processor = AutoImageProcessor.from_pretrained("openmmlab/upernet-convnext-small")
    image_segmentor = UperNetForSemanticSegmentation.from_pretrained("openmmlab/upernet-convnext-small")
    
    pixel_values = image_processor(image, return_tensors="pt").pixel_values
    
    with torch.no_grad():
      outputs = image_segmentor(pixel_values)
    
    seg = image_processor.post_process_semantic_segmentation(outputs, target_sizes=[image.size[::-1]])[0]
    
    color_seg = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8) # height, width, 3
    
    for label, color in enumerate(palette):
        color_seg[seg == label, :] = color
    
    color_seg = color_seg.astype(np.uint8)
    
    image = Image.fromarray(color_seg)
    """

    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-seg", torch_dtype=torch.float16
    )

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", controlnet=controlnet, safety_checker=None, torch_dtype=torch.float16
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    # Remove if you do not have xformers installed
    # see https://huggingface.co/docs/diffusers/v0.13.0/en/optimization/xformers#installing-xformers
    # for installation instructions
    #pipe.enable_xformers_memory_efficient_attention()

    pipe.enable_model_cpu_offload()

    pipe.enable_model_cpu_offload()
    concat_captions = ''
    for i in captions[file]:
        concat_captions += " " + i
    image = pipe(concat_captions, image, num_inference_steps=20).images[0]

    image.save(f'./datasets/generated_images_from_combined_binary/q{quality}/{file:012d}.png')
