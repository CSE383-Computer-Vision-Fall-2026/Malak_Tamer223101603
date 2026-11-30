# Lab 01 - Digital Images as Matrices
# CSE383 Computer Vision | Fall 2026
# Malak Taima - 223101603


# ---------------- Setup ----------------

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import data

I = data.camera()       # gray 512x512
C = data.astronaut()    # RGB 512x512x3
M, N = I.shape

def storage_bytes(M, N, k, channels=1):
    return M * N * k * channels / 8

def quantize(img, k):
    step = 256 // (2 ** k)
    return (img // step) * step + step // 2


# ---------------- Task 1: Pixel manipulation ----------------

print("center pixel =", I[M // 2, N // 2])

J = I.copy()
J[0:50, 0:50] = 255

I_neg = 255 - I

G = np.full((16, 16), 255, dtype=np.uint8)   # letter G
G[2:4, 4:13] = 0
G[4:12, 2:4] = 0
G[12:14, 4:13] = 0
G[8:12, 11:13] = 0
G[8:10, 8:13] = 0
G[3, 3] = G[12, 3] = 0
G[4, 11:13] = 0

fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
for a, img, t in zip(ax, [I, J, I_neg, G], ["I", "J", "negative", "G"]):
    a.imshow(img, cmap="gray", vmin=0, vmax=255)
    a.set_title(t)
    a.axis("off")
plt.show()


# ---------------- Task 2: Bit depth ----------------

for r, c, k, ch in [(512, 512, 8, 1), (512, 512, 4, 1), (512, 512, 1, 1), (1920, 1080, 8, 3)]:
    print(r, "x", c, "x", ch, " k =", k, " L =", 2 ** k, " KB =", storage_bytes(r, c, k, ch) / 1024)

fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
for a, k in zip(ax, [6, 5, 4, 3]):
    a.imshow(quantize(I, k), cmap="gray", vmin=0, vmax=255)
    a.set_title("k = " + str(k))
    a.axis("off")
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 3))
ax[0].hist(I.ravel(), bins=256, range=(0, 256))
ax[0].set_title("original")
ax[1].hist(quantize(I, 3).ravel(), bins=256, range=(0, 256))
ax[1].set_title("k = 3")
plt.show()


# ---------------- Task 3: Thresholding ----------------

T_otsu, _ = cv2.threshold(I, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Otsu threshold =", T_otsu)

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
for a, t in zip(ax, [50, 100, 150, 200, T_otsu]):
    a.imshow(I > t, cmap="gray")
    a.set_title("T = " + str(int(t)))
    a.axis("off")
plt.show()

B = (I > 128).astype(np.uint8)
print("needed:", M * N // 8, "bytes")
print("B.nbytes:", B.nbytes, "bytes")


# ---------------- Task 4: Color channels ----------------

swapped = C[:, :, ::-1]

no_green = C.copy()
no_green[:, :, 1] = 0

stripes = np.zeros((100, 300, 3), dtype=np.uint8)
stripes[:, :100] = [0, 255, 255]      # cyan
stripes[:, 100:200] = [255, 0, 255]   # magenta
stripes[:, 200:] = [255, 255, 0]      # yellow

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, img, t in zip(ax, [swapped, no_green, stripes], ["R and B swapped", "green = 0", "stripes"]):
    a.imshow(img)
    a.set_title(t)
    a.axis("off")
plt.show()


# ---------------- Task 5: Color spaces ----------------

Cf = C.astype(float)
gray_avg = Cf.mean(axis=2).astype(np.uint8)
gray_w = (0.299 * Cf[:, :, 0] + 0.587 * Cf[:, :, 1] + 0.114 * Cf[:, :, 2]).round().astype(np.uint8)
diff = gray_avg.astype(int) - gray_w.astype(int)

hsv = cv2.cvtColor(C, cv2.COLOR_RGB2HSV)
mask = cv2.inRange(hsv, np.array([0, 100, 80]), np.array([20, 255, 255]))
masked = cv2.bitwise_and(C, C, mask=mask)

hsv2 = hsv.copy()
hsv2[:, :, 1] = np.clip(hsv[:, :, 1].astype(int) * 2, 0, 255)
more_sat = cv2.cvtColor(hsv2, cv2.COLOR_HSV2RGB)

fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
ax[0].imshow(diff, cmap="bwr", vmin=-30, vmax=30)
ax[1].imshow(mask, cmap="gray")
ax[2].imshow(masked)
ax[3].imshow(more_sat)
for a, t in zip(ax, ["avg - weighted", "mask", "masked", "saturation x 2"]):
    a.set_title(t)
    a.axis("off")
plt.show()


# ---------------- Task 6: Resolution ----------------

small = I[::8, ::8]   # 64x64
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, name, m in zip(ax, ["NEAREST", "LINEAR", "CUBIC"],
                      [cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC]):
    a.imshow(cv2.resize(small, (512, 512), interpolation=m), cmap="gray")
    a.set_title(name)
    a.axis("off")
plt.show()

fig, ax = plt.subplots(2, 3, figsize=(10, 7))
for r, k in enumerate([8, 2]):
    for c, s in enumerate([512, 128, 32]):
        f = 512 // s
        ax[r, c].imshow(quantize(I[::f, ::f], k), cmap="gray", vmin=0, vmax=255)
        ax[r, c].set_title(f"{s}x{s}, k = {k}")
        ax[r, c].axis("off")
plt.show()


# ---------------- Task 7: Bayer ----------------

mosaic = np.zeros((512, 512), dtype=np.uint8)
mosaic[0::2, 0::2] = C[0::2, 0::2, 0]   # R
mosaic[0::2, 1::2] = C[0::2, 1::2, 1]   # G
mosaic[1::2, 0::2] = C[1::2, 0::2, 1]   # G
mosaic[1::2, 1::2] = C[1::2, 1::2, 2]   # B

rebuilt = cv2.cvtColor(mosaic, cv2.COLOR_BayerBG2RGB)
wrong = cv2.cvtColor(mosaic, cv2.COLOR_BayerRG2RGB)
print("fraction measured:", mosaic.size / C.size)

err = np.abs(rebuilt.astype(int) - C.astype(int)).sum(axis=2)
fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
ax[0].imshow(err, cmap="hot", vmax=150)
ax[0].set_title("error")
ax[1].imshow(wrong)
ax[1].set_title("BayerRG2RGB")
for a in ax:
    a.axis("off")
plt.show()


# ---------------- Task 8: Bitmap vs. vector ----------------

fig, ax = plt.subplots(figsize=(3, 3))
ax.add_patch(plt.Circle((0.5, 0.5), 0.4, fill=False, lw=2))
ax.set_aspect("equal")
ax.axis("off")
fig.savefig("circle.svg")
plt.close(fig)

bmp = np.full((16, 16), 255, dtype=np.uint8)
cv2.circle(bmp, (8, 8), 6, 0, 1)
cv2.imwrite("circle.png", bmp)
print("saved circle.svg and circle.png")


# ---------------- Task 9: describe_image(img) ----------------

def describe_image(img, name):
    values = np.unique(img)
    levels = len(values)
    if np.isin(values, [0, 1]).all() or np.isin(values, [0, 255]).all():
        kind = "binary"
    elif img.ndim == 2:
        kind = "grayscale"
    else:
        kind = "color"
    rows, cols = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    k = max(1, int(np.ceil(np.log2(levels))))
    b = storage_bytes(rows, cols, k, ch)
    print(f"{name}: {kind}, {rows}x{cols}x{ch}, {img.dtype}, {levels} levels, "
          f"min {img.min()}, max {img.max()}, mean {img.mean():.1f}, k = {k}, b = {b:.0f} bytes")

describe_image(I, "I")
describe_image(quantize(I, 2), "quantize(I, 2)")
describe_image(B, "B")
describe_image(C, "C")
describe_image(mosaic, "mosaic")


# ---------------- Task 10: Pixel art ----------------

navy, gold, white = [20, 40, 90], [240, 190, 40], [255, 255, 255]
blue, black = [40, 150, 220], [0, 0, 0]

emblem = np.zeros((12, 12, 3), dtype=np.uint8)   # an eye
emblem[:, :] = navy
emblem[[0, -1], :] = gold
emblem[:, [0, -1]] = gold
emblem[3, 4:8] = white
emblem[4, 2:10] = white
emblem[5:7, 1:11] = white
emblem[7, 2:10] = white
emblem[8, 4:8] = white
emblem[4:8, 5:7] = blue
emblem[5:7, 4:8] = blue
emblem[5:7, 5:7] = black
emblem[5, 6] = white

big = cv2.resize(emblem, (480, 480), interpolation=cv2.INTER_NEAREST)
cv2.imwrite("emblem.png", cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
describe_image(emblem, "emblem 12x12")
describe_image(big, "emblem 480x480")

plt.figure(figsize=(3, 3))
plt.imshow(big)
plt.axis("off")
plt.show()

# bonus
gray = cv2.cvtColor(C, cv2.COLOR_RGB2GRAY)
g3 = quantize(gray, 3)
g64 = g3[::8, ::8]
binary = (g64 > 128).astype(np.uint8)

imgs = [C, gray, g3, g64, binary]
names = ["color", "gray", "3-bit", "64x64", "binary"]
sizes = [storage_bytes(512, 512, 8, 3), storage_bytes(512, 512, 8), storage_bytes(512, 512, 3),
         storage_bytes(64, 64, 3), storage_bytes(64, 64, 1)]

fig, ax = plt.subplots(1, 5, figsize=(15, 3.8))
for a, img, n, s in zip(ax, imgs, names, sizes):
    a.imshow(img, cmap="gray", vmin=0, vmax=1 if n == "binary" else 255)
    a.set_title(f"{n}\n{s:.0f} bytes")
    a.axis("off")
plt.show()
