# Lab 06 - Pixel Tricks: Slicing, Arithmetic and Logic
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
        a.imshow(img, cmap="gray", vmin=0, vmax=1 if img.max() <= 1 else 255)
        a.set_title(t)
        a.axis("off")
    plt.show()

def psnr(ref, test):
    mse = np.mean((ref.astype(float) - test.astype(float)) ** 2)
    return np.inf if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def piecewise(img, r1, s1, r2, s2, L=256):
    r = np.arange(L, dtype=float)
    if r1 == r2:
        lut = np.where(r < r1, s1, s2)
    else:
        lut = np.interp(r, [0, r1, r2, L - 1], [0, s1, s2, L - 1])
    return np.round(lut).astype(np.uint8)[img]

def bitplane(img, k):
    return (img >> k) & 1


# ---------------- Task 1: Contrast stretching ----------------

ex = np.array([[110, 120, 90, 130],
               [91, 94, 98, 200],
               [90, 91, 99, 100],
               [82, 96, 85, 90]], dtype=np.uint8)
print(piecewise(ex, 95, 0, 95, 255))
print("value 95 ->", piecewise(np.uint8([95]), 95, 0, 95, 255))

print("slope 255 / 35 =", 255 / 35)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].plot(piecewise(np.arange(256, dtype=np.uint8), 100, 0, 135, 255))
ax[0].set_title("transfer curve")
ax[0].set_xlabel("r")
ax[0].set_ylabel("s")
ax[1].imshow(piecewise(I, 100, 0, 135, 255), cmap="gray")
ax[1].set_title("result")
ax[1].axis("off")
plt.show()

low = np.clip(np.round(0.3 * I + 90), 0, 255).astype(np.uint8)
stretched = piecewise(low, int(low.min()), 0, int(low.max()), 255)
print("gray levels in low:", len(np.unique(low)), " in stretched:", len(np.unique(stretched)))
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
for a, im, t in zip(ax, [low, stretched], ["low", "stretched"]):
    a.bar(range(256), np.bincount(im.ravel(), minlength=256))
    a.set_title(t)
plt.show()


# ---------------- Task 2: Slicing ----------------

A = np.array([[167, 133, 111], [144, 140, 135], [159, 154, 148]], dtype=np.uint8)
print("plane 0:\n", bitplane(A, 0))
print("plane 7:\n", bitplane(A, 7))
print("plane 7 == I >= 128:", np.array_equal(bitplane(I, 7), (I >= 128).astype(np.uint8)))

rows = []
for n in range(1, 6):
    mask = (0xFF << (8 - n)) & 0xFF
    rows.append([n, bin(mask), round(psnr(I, I & mask), 2)])
print(pd.DataFrame(rows, columns=["n", "mask", "PSNR (dB)"]).to_string(index=False))

print(f"plane 7 is 1 for {100 * bitplane(I, 7).mean():.0f}% of the pixels")
show_row([I, I & 0b11110000, I & 0b01110000], ["original", "planes 7-4", "planes 6, 5, 4"])


# ---------------- Task 3: Arithmetic ----------------

rng = np.random.default_rng(6)

for N in [1, 4, 16, 64]:
    frames = [I + rng.normal(0, 30, I.shape) for _ in range(N)]
    avg = np.clip(np.round(np.mean(frames, axis=0)), 0, 255).astype(np.uint8)
    print(f"N = {N}: PSNR {psnr(I, avg):.1f} dB")
print("theory:", round(20 * np.log10(2), 2), "dB per 4x frames")

before = I.copy()
after = I.copy()
cv2.circle(after, (380, 150), 30, 40, -1)
before = np.clip(before + rng.normal(0, 8, I.shape), 0, 255).astype(np.uint8)
after = np.clip(after + rng.normal(0, 8, I.shape), 0, 255).astype(np.uint8)
diff = cv2.absdiff(after, before)
show_row([after - before, diff], ["after - before (uint8)", "absdiff"], size=4)

for t in [10, 20, 40, 80]:
    print(f"threshold {t}: {(diff > t).sum()} pixels")
show_row([(diff > t).astype(np.uint8) for t in [10, 20, 40, 80]], ["> 10", "> 20", "> 40", "> 80"], size=3)

print(np.array([[6, 8, 2, 0], [12, 200, 20, 10]]) / 2)


# ---------------- Task 4: Logic and compositing ----------------

a = np.array([[1, 2, 3, 9], [7, 3, 6, 4]], dtype=np.uint8)
b = np.array([[1, 1, 1, 1], [2, 2, 2, 2]], dtype=np.uint8)
m = np.array([[254, 0, 4, 246], [248, 0, 1, 251]], dtype=np.uint8)
print("a AND b =\n", a & b)
print("a OR m =\n", a | m)

roi = np.zeros_like(I)
cv2.circle(roi, (256, 200), 120, 255, -1)
print("I & roi == I * (roi // 255):", np.array_equal(I & roi, I * (roi // 255)))

B = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY)
F = I
def over(alpha):
    return np.round((1 - alpha) * B + alpha * F).astype(np.uint8)

z = (slice(60, 120), slice(180, 260))
show_row([over(roi / 255.0)[z], over(cv2.GaussianBlur(roi, (0, 0), 12) / 255.0)[z]],
         ["hard matte", "soft matte"], size=4.5)


# ---------------- Task 5: Reveal, then hide ----------------

# given cell
_msg = np.zeros(I.shape, np.uint8)
cv2.putText(_msg, bytes([67, 86, 32, 73, 83, 32, 70, 85, 78]).decode(),
            (40, 280), cv2.FONT_HERSHEY_SIMPLEX, 3, 1, 8)
secret_img = (I & 0b11111110) | _msg
print(f"secret_img vs I: PSNR {psnr(I, secret_img):.1f} dB")

def check_hide(stego, cover, secret):
    ok_bits = np.array_equal(stego & 1, (secret > 127).astype(np.uint8))
    ok_cover = np.array_equal(stego >> 1, cover >> 1)
    result = "PASS" if ok_bits and ok_cover else "not yet"
    print(f"message in plane 0: {ok_bits}   planes 1-7 unchanged: {ok_cover}"
          f"   PSNR {psnr(cover, stego):.1f} dB   -> {result}")

show_row([secret_img, bitplane(secret_img, 7), bitplane(secret_img, 0)],
         ["secret_img", "plane 7", "plane 0"])

def hide(cover, secret):
    cleared = cover & 0b11111110             # clear plane 0
    bits = (secret > 127).astype(np.uint8)   # 1 where text is white
    return cleared | bits                    # write bits into plane 0

cover = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY)
secret = np.zeros(cover.shape, np.uint8)
cv2.putText(secret, "223101603", (20, 270), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 255, 6)
stego = hide(cover, secret)
check_hide(stego, cover, secret)

from_jpg = cv2.imdecode(cv2.imencode(".jpg", stego, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_GRAYSCALE)
from_png = cv2.imdecode(cv2.imencode(".png", stego)[1], cv2.IMREAD_GRAYSCALE)
show_row([bitplane(stego, 0), bitplane(from_jpg, 0), bitplane(from_png, 0)],
         ["stego", "after JPEG 95", "after PNG"])
print("PNG keeps the message:", np.array_equal(from_png, stego))

# bonus: hide a whole image in the bottom 4 planes
both = (cover & 0b11110000) | (I >> 4)
recovered = (both & 0b00001111) << 4
show_row([both, recovered], ["cover with hidden image", "recovered"], size=4)
