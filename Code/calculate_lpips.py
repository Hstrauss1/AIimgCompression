import lpips
import torch
from PIL import Image
import torchvision.transforms as transforms
import cv2 as cv
import pandas as pd
import torchvision.transforms.functional as F

# Initialize the LPIPS model (using the 'alex' network by default)
loss_fn_alex = lpips.LPIPS(net='alex')  #

def calculate_lpips_lpips_library(img_path1, img_path2):
    # Load images using Pillow and convert to RGB
    img1_pil = Image.open(img_path1).convert('RGB')
    img2_pil = Image.open(img_path2).convert('RGB')

    # Define the necessary transformations for LPIPS:
    # 1. Convert PIL Image to PyTorch Tensor
    # 2. Scale values from [0, 1] to [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    img1_t = transform(img1_pil)
    img2_t = transform(img2_pil)

    # Add a batch dimension (NxCxHxW format expected, N=1 for single pair)
    img1_t = img1_t.unsqueeze(0)
    img2_t = img2_t.unsqueeze(0)

    if img2_t.shape != img1_t.shape:
        padding = (0, 0, img1_t.shape[3]-img2_t.shape[3], img1_t.shape[2]-img2_t.shape[2])
        img2_t = F.pad(img2_t, padding)

    # Calculate the LPIPS distance
    with torch.no_grad():
        distance = loss_fn_alex(img1_t, img2_t)

    return distance.item()

file_names = pd.read_csv("./datasets/stuff_annotations_trainval2017/annotations/deprecated-challenge2017/val-ids.txt", header=None)
file_names = file_names.to_numpy()
file_names = file_names.flatten()
quality = 6
avg_lpips = 0
for file in file_names[:100]:
    orig = f"./datasets/val2017/{file:012d}.jpg"
    recon = f"./datasets/generated_images/q{quality}/{file:012d}.png"
    avg_lpips += calculate_lpips_lpips_library(orig, recon)

avg_lpips = avg_lpips/100
print(avg_lpips)