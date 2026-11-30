# Lab 02 - Image Enhancement and Convolution
# CSE383 Computer Vision | Fall 2026
# Malak Taima - 223101603


# ---------------- Setup ----------------

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data

I = data.camera()
moon = data.moon()

def point_op(img, a=1.0, b=0.0):
    return np.clip(a * img.astype(float) + b, 0, 255).astype(np.uint8)

def gamma_lut(gamma):
    v = np.arange(256)
    return np.round(255 * (v / 255) ** gamma).astype(np.uint8)

def psnr(ref, test):
    mse = np.mean((ref.astype(float) - test.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

def correlate2d(img, kernel):
    kh, kw = kernel.shape
    padded = np.pad(img.astype(float), ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="edge")
    out = np.zeros(img.shape)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.sum(padded[i:i + kh, j:j + kw] * kernel)
    return out

def convolve2d(img, kernel):
    return correlate2d(img, np.flip(kernel))


# ---------------- Task 1: Point operations ----------------

bug = I + 60                 # uint8 wraps after 255
good = point_op(I, 1, 60)    # float then clip
print("sky pixel:", I[50, 400], " I + 60 =", bug[50, 400], " point_op =", good[50, 400])

fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
ax[0].imshow(bug, cmap="gray", vmin=0, vmax=255)
ax[0].set_title("I + 60")
ax[1].imshow(good, cmap="gray", vmin=0, vmax=255)
ax[1].set_title("point_op(I, 1, 60)")
for a in ax:
    a.add_patch(plt.Rectangle((300, 10), 200, 120, fill=False, edgecolor="red", lw=2))
    a.axis("off")
plt.show()

def linear_map(img, lo, hi):
    a = 255.0 / (hi - lo)
    return point_op(img, a, -a * lo)

fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
for a, g in zip(ax[:3], [0.3, 0.7, 0.5]):
    a.imshow(cv2.LUT(I, gamma_lut(g)), cmap="gray", vmin=0, vmax=255)
    a.set_title(f"gamma = {g}")
    a.axis("off")
ax[3].plot(np.arange(256), gamma_lut(0.5))
ax[3].plot([0, 255], [0, 255], "k--")
ax[3].set_title("curve, gamma = 0.5")
plt.show()


# ---------------- Task 2: Contrast enhancement ----------------

minmax = linear_map(moon, int(moon.min()), int(moon.max()))
print("moon min / max:", moon.min(), moon.max())
print("min-max changed anything?", not np.array_equal(minmax, moon))
lo, hi = np.percentile(moon, [1, 99])
print("1% / 99%:", lo, hi)
stretched = linear_map(moon, lo, hi)

def my_equalize(img):
    cdf = np.cumsum(np.bincount(img.ravel(), minlength=256))
    cdf_min = cdf[cdf > 0].min()
    lut = np.round(255 * (cdf - cdf_min) / (img.size - cdf_min))
    return np.clip(lut, 0, 255).astype(np.uint8)[img]

eq = my_equalize(moon)
print("max diff with cv2:", np.abs(eq.astype(int) - cv2.equalizeHist(moon).astype(int)).max())

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(moon)
fig, ax = plt.subplots(2, 4, figsize=(14, 6.5))
for c, (img, t) in enumerate(zip([moon, stretched, eq, clahe],
                                 ["original", "percentile stretch", "equalized", "CLAHE"])):
    ax[0, c].imshow(img, cmap="gray", vmin=0, vmax=255)
    ax[0, c].set_title(t)
    ax[0, c].axis("off")
    ax[1, c].hist(img.ravel(), bins=256, range=(0, 256))
plt.show()


# ---------------- Task 3: Convolution by hand ----------------

f = np.array([[10, 10, 10, 10, 10],
              [10, 20, 30, 20, 10],
              [10, 30, 90, 30, 10],
              [10, 20, 30, 20, 10],
              [10, 10, 10, 10, 10]], dtype=float)
print("center value:", correlate2d(f, np.ones((3, 3)) / 9)[2, 2].round(2))

k = np.zeros((3, 3))
k[1, 2] = 1    # shift kernel
print("correlation:\n", correlate2d(f, k))
print("convolution:\n", convolve2d(f, k))

box31 = np.ones((31, 31)) / 31 ** 2
const = cv2.filter2D(I, -1, box31, borderType=cv2.BORDER_CONSTANT)
refl = cv2.filter2D(I, -1, box31, borderType=cv2.BORDER_REFLECT_101)
print("corner: constant =", const[0, 0], " reflect =", refl[0, 0], " original =", I[0, 0])

fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(const[:80, :80], cmap="gray", vmin=0, vmax=255)
ax[0].set_title("BORDER_CONSTANT")
ax[1].imshow(refl[:80, :80], cmap="gray", vmin=0, vmax=255)
ax[1].set_title("BORDER_REFLECT_101")
for a in ax:
    a.axis("off")
plt.show()


# ---------------- Task 4: rescue(img) ----------------

damaged = cv2.LUT(I, gamma_lut(2.2)).astype(float)     # given cell
damaged = np.round(20 + damaged * 100 / 255).astype(np.uint8)
print(f"damaged: {psnr(I, damaged):.2f} dB")
print(f"equalizeHist: {psnr(I, cv2.equalizeHist(damaged)):.2f} dB")
print("damaged min / max:", damaged.min(), damaged.max())

step1 = linear_map(damaged, 20, 120)
for g in [0.35, 0.40, 0.45, 0.50, 0.55]:
    print(f"gamma {g:.2f}: {psnr(I, cv2.LUT(step1, gamma_lut(g))):.2f} dB")

def rescue(img):
    out = linear_map(img, int(img.min()), int(img.max()))   # undo squeeze
    return cv2.LUT(out, gamma_lut(0.45))                     # undo gamma 2.2

fixed = rescue(damaged)
swapped = linear_map(cv2.LUT(damaged, gamma_lut(0.45)), 20, 120)
print(f"rescue: {psnr(I, fixed):.2f} dB")
print(f"swapped order: {psnr(I, swapped):.2f} dB")

fig, ax = plt.subplots(2, 3, figsize=(12, 7))
for c, (img, t) in enumerate(zip([damaged, fixed, I], ["damaged", "rescue", "original"])):
    ax[0, c].imshow(img, cmap="gray", vmin=0, vmax=255)
    ax[0, c].set_title(t)
    ax[0, c].axis("off")
    ax[1, c].hist(img.ravel(), bins=256, range=(0, 256))
plt.show()


# ---------------- Task 5: Design your own kernel ----------------

motion_h = np.zeros((15, 15))
motion_h[7, :] = 1 / 15          # horizontal motion blur
motion_d = np.eye(15) / 15       # diagonal motion blur
emboss = np.array([[-2, -1, 0],
                   [-1, 1, 1],
                   [0, 1, 2]], dtype=float)

fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
for a, kern, t in zip(ax, [motion_h, motion_d, emboss], ["horizontal blur", "diagonal blur", "emboss"]):
    a.imshow(cv2.filter2D(I, -1, kern), cmap="gray", vmin=0, vmax=255)
    a.set_title(t)
    a.axis("off")
plt.show()

print(f"Bonus, my rescue PSNR: {psnr(I, rescue(damaged)):.2f} dB")
