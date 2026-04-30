import cv2
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
import torch
import numpy as np
from diffusers.utils import load_image
import pandas as pd
from tqdm import tqdm
import json

"""
image = load_image("./datasets/coco2017_generated_edge_maps/000000000285.png")
image = np.array(image)

low_threshold = 100
high_threshold = 200

image = cv2.Canny(image, low_threshold, high_threshold)
image = image[:, :, None]
image = np.concatenate([image, image, image], axis=2)
image = Image.fromarray(image)
image.show()
"""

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
    image = load_image(f"./datasets/decomp_edge/q{quality}/{file:012d}.png").convert('RGB')

    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16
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

    concat_captions = ''
    for i in captions[file]:
        concat_captions += " " + i
    image = pipe(concat_captions, image, num_inference_steps=20).images[0]

    image.save(f'./datasets/generated_images_from_edges/q{quality}/{file:012d}.png')
