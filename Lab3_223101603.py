# Lab 03 - Smoothing, Sharpening and Gradients
# CSE383 Computer Vision | Fall 2026
# Malak Taima - 223101603


# ---------------- Setup ----------------

import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from skimage import data

I = data.camera()

def show_row(images, titles, size=3.5):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size))
    for a, img, t in zip(ax, images, titles):
        a.imshow(img, cmap="gray", vmin=0, vmax=255)
        a.set_title(t)
        a.axis("off")
    plt.show()

def psnr(ref, test):
    mse = np.mean((ref.astype(float) - test.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

def point_op(img, a=1.0, b=0.0):
    return np.clip(a * img.astype(float) + b, 0, 255).astype(np.uint8)

# noisy images from D.1
rng = np.random.default_rng(383)
noisy_g = np.clip(I + rng.normal(0, 20, I.shape), 0, 255).astype(np.uint8)
noisy_sp = I.copy()
r = rng.random(I.shape)
noisy_sp[r < 0.03] = 0
noisy_sp[r > 0.97] = 255


# ---------------- Task 1: Which filter for which noise? ----------------

def smooth_all(img):
    return {"box 5x5": cv2.blur(img, (5, 5)),
            "gauss 5x5": cv2.GaussianBlur(img, (5, 5), 1.2),
            "median 5": cv2.medianBlur(img, 5),
            "bilateral": cv2.bilateralFilter(img, 9, 50, 9)}

table = pd.DataFrame({
    "Gaussian noise": {k: round(psnr(I, v), 2) for k, v in smooth_all(noisy_g).items()},
    "salt & pepper": {k: round(psnr(I, v), 2) for k, v in smooth_all(noisy_sp).items()}})
print(f"noisy_g: {psnr(I, noisy_g):.2f} dB, noisy_sp: {psnr(I, noisy_sp):.2f} dB")
print(table)

sizes = [1, 3, 5, 7, 9, 11, 13, 15]    # 1 = no blur
scores = [psnr(I, noisy_g)] + [psnr(I, cv2.GaussianBlur(noisy_g, (k, k), 0)) for k in sizes[1:]]
plt.figure(figsize=(6, 3.2))
plt.plot(sizes, scores, "o-")
plt.xlabel("kernel size")
plt.ylabel("PSNR (dB)")
plt.grid(alpha=0.3)
plt.show()

g1 = cv2.getGaussianKernel(5, 1.2)
G = g1 @ g1.T
x, y = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
my_G = np.exp(-(x ** 2 + y ** 2) / (2 * 1.2 ** 2))
my_G = my_G / my_G.sum()
print("my kernel equals G:", np.allclose(my_G, G))


# ---------------- Task 2: Sharpening ----------------

lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
L = cv2.filter2D(I.astype(float), -1, lap)
sharp_lap = np.clip(I - L, 0, 255).astype(np.uint8)

k5 = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float)
one = np.clip(cv2.filter2D(I.astype(float), -1, k5), 0, 255).astype(np.uint8)
print("same as sharp_lap:", np.array_equal(one, sharp_lap))

def unsharp(img, k):
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=2)
    return cv2.addWeighted(img, 1 + k, blur, -k, 0)

z = (slice(250, 400), slice(230, 380))    # tripod
show_row([I[z], unsharp(I, 0.5)[z], unsharp(I, 1.5)[z], unsharp(I, 4)[z]],
         ["original", "k = 0.5", "k = 1.5", "k = 4"])

sharp_noisy = unsharp(noisy_g, 1.5)
better = unsharp(cv2.bilateralFilter(noisy_g, 9, 50, 9), 0.5)
print(f"noisy_g: {psnr(I, noisy_g):.2f} dB")
print(f"sharpened: {psnr(I, sharp_noisy):.2f} dB")
print(f"denoise then sharpen: {psnr(I, better):.2f} dB")
show_row([noisy_g, sharp_noisy, better], ["noisy", "sharpened k = 1.5", "bilateral + k = 0.5"])


# ---------------- Task 3: Gradients ----------------

def to_u8(x):
    x = np.abs(x)
    return (255 * x / x.max()).astype(np.uint8)

gx8 = cv2.Sobel(I, cv2.CV_8U, 1, 0, ksize=3)
gx = cv2.Sobel(I, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(I, cv2.CV_64F, 0, 1, ksize=3)
print("pixels with negative gx:", (gx < 0).sum())
show_row([gx8, to_u8(gx)], ["gx CV_8U", "|gx| CV_64F"], size=4)

mag = np.hypot(gx, gy)
maps = [(mag > np.percentile(mag, p)).astype(np.uint8) * 255 for p in [80, 90, 95]]
show_row(maps, ["80%", "90%", "95%"])

Ib = cv2.GaussianBlur(I, (0, 0), 2)
mag_b = np.hypot(cv2.Sobel(Ib, cv2.CV_64F, 1, 0), cv2.Sobel(Ib, cv2.CV_64F, 0, 1))
map_b = (mag_b > np.percentile(mag_b, 90)).astype(np.uint8) * 255
show_row([maps[1], map_b], ["90%, no blur", "90%, after blur"], size=4)


# ---------------- Task 4: rescue(img) ----------------

# given cell
rng = np.random.default_rng(2026)
damaged = point_op(I, 0.45, 40).astype(float)
damaged += rng.normal(0, 12, I.shape)
r = rng.random(I.shape)
damaged[r < 0.02] = 0
damaged[r > 0.98] = 255
damaged = np.clip(damaged, 0, 255).astype(np.uint8)
print(f"Damaged PSNR: {psnr(I, damaged):.2f} dB")

def rescue(img):
    out = cv2.medianBlur(img, 3)                 # dead / hot pixels
    out = cv2.GaussianBlur(out, (0, 0), 1)       # sensor noise
    return point_op(out, 1 / 0.45, -40 / 0.45)   # undo g = 0.45 f + 40

fixed = rescue(damaged)
print(f"rescue: {psnr(I, fixed):.2f} dB")

print("damaged min / max:", damaged.min(), damaged.max())
lo, hi = int(damaged.min()), int(damaged.max())
first = point_op(damaged, 255 / (hi - lo), -255 * lo / (hi - lo))
print(f"min-max stretch first: {psnr(I, first):.2f} dB")
print(f"rescue + sharpening: {psnr(I, unsharp(fixed, 0.5)):.2f} dB")

show_row([damaged, fixed, I], ["damaged", "rescue", "original"], size=4)
