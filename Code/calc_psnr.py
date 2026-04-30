from skimage.metrics import peak_signal_noise_ratio as psnr
import pandas as pd
import cv2 as cv

file_names = pd.read_csv("./datasets/stuff_annotations_trainval2017/annotations/deprecated-challenge2017/val-ids.txt", header=None)
file_names = file_names.to_numpy()
file_names = file_names.flatten()
quality = 6
avg_psnr = 0
for file in file_names[:100]:
    orig = cv.imread(f"./datasets/val2017/{file:012d}.jpg")
    recon = cv.imread(f"./datasets/decomp_seg/q{quality}/{file:012d}.png")
    avg_psnr += psnr(orig, recon, data_range=1.0)

avg_psnr = avg_psnr/100
print(avg_psnr)