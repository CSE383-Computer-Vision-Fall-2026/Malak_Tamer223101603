# Lab 05 - Color Spaces from Scratch
# CSE383 Computer Vision | Fall 2026
# Malak Taima - 223101603


# ---------------- Setup (given functions) ----------------

import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from skimage import data

def show_row(images, titles, size=3.5):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size))
    for a, im, t in zip(ax, images, titles):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None, interpolation="nearest")
        a.set_title(t)
        a.axis("off")
    plt.show()

def psnr(ref, test):
    mse = np.mean((ref.astype(float) - test.astype(float)) ** 2)
    return np.inf if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def rgb_to_hsv_pixel(R, G, B):
    r, g, b = R / 255, G / 255, B / 255
    cmax, cmin = max(r, g, b), min(r, g, b)
    delta = cmax - cmin
    if delta == 0:
        H = 0.0
    elif cmax == r:
        H = 60 * (((g - b) / delta) % 6)
    elif cmax == g:
        H = 60 * ((b - r) / delta + 2)
    else:
        H = 60 * ((r - g) / delta + 4)
    S = 0.0 if cmax == 0 else delta / cmax
    return H, S, cmax

def rgb2hsv(img):
    f = img.astype(float) / 255
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    cmax, cmin = f.max(axis=2), f.min(axis=2)
    delta = cmax - cmin
    d = np.where(delta == 0, 1, delta)
    H = np.where(cmax == b, 60 * ((r - g) / d + 4), 0.0)
    H = np.where(cmax == g, 60 * ((b - r) / d + 2), H)
    H = np.where(cmax == r, 60 * (((g - b) / d) % 6), H)
    H = np.where(delta == 0, 0, H)
    S = np.where(cmax == 0, 0, delta / np.where(cmax == 0, 1, cmax))
    return np.stack([H, S, cmax], axis=2)

def hsv2rgb(hsv):
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    C = V * S
    X = C * (1 - np.abs((H / 60) % 2 - 1))
    m = V - C
    sector = (H // 60).astype(int) % 6
    z = np.zeros_like(C)
    pick = lambda *vals: np.select([sector == k for k in range(6)], vals)
    rgb = np.stack([pick(C, X, z, z, X, C), pick(X, C, C, X, z, z),
                    pick(z, z, X, C, C, X)], axis=2) + m[..., None]
    return np.round(rgb * 255).astype(np.uint8)

def rgb2ycbcr(img):
    R, G, B = [img[..., i].astype(float) for i in range(3)]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128 + 0.5 * R - 0.418688 * G - 0.081312 * B
    return np.stack([Y, Cb, Cr], axis=2)

def ycbcr2rgb(ycc):
    Y, Cb, Cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    rgb = np.stack([Y + 1.402 * Cr, Y - 0.344136 * Cb - 0.714136 * Cr, Y + 1.772 * Cb], axis=2)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)

def subsample(ycc, J, a, b):
    out = ycc.copy()
    bw = J // a
    bh = 2 if b == 0 else 1
    h, w = ycc.shape[:2]
    h2, w2 = h - h % bh, w - w % bw
    for c in (1, 2):
        avg = ycc[:h2, :w2, c].reshape(h2 // bh, bh, w2 // bw, bw).mean(axis=(1, 3))
        out[:h2, :w2, c] = np.repeat(np.repeat(avg, bh, axis=0), bw, axis=1)
    return out

def rgb2cmyk(img):
    f = img.astype(float) / 255
    K = 1 - f.max(axis=2)
    d = np.where(K == 1, 1, 1 - K)
    return np.stack([(1 - f[..., 0] - K) / d, (1 - f[..., 1] - K) / d,
                     (1 - f[..., 2] - K) / d, K], axis=2)

def check(result, original=data.astronaut()):
    suit = rgb2hsv(result)[..., 0][380:480, 120:220]
    blue = ((suit >= 190) & (suit <= 250)).mean()
    face = np.abs(result[110:200, 190:280].astype(int) - original[110:200, 190:280]).mean()
    flag = np.abs(result[60:250, 0:40].astype(int) - original[60:250, 0:40]).mean()
    ok = blue >= 0.6 and face <= 2 and flag <= 1
    print(f"suit blue: {blue:.0%} (need >= 60%)  face change: {face:.1f} (need <= 2)  "
          f"flag change: {flag:.1f} (need <= 1)  -> {'PASS' if ok else 'not yet'}")

img = data.astronaut()


# ---------------- Task 1: HSV ----------------

def hsv_to_rgb_pixel(H, S, V):
    C = V * S
    X = C * (1 - abs((H / 60) % 2 - 1))
    m = V - C
    if H < 60:
        r, g, b = C, X, 0
    elif H < 120:
        r, g, b = X, C, 0
    elif H < 180:
        r, g, b = 0, C, X
    elif H < 240:
        r, g, b = 0, X, C
    elif H < 300:
        r, g, b = X, 0, C
    else:
        r, g, b = C, 0, X
    return tuple(round((v + m) * 255) for v in (r, g, b))

print("round trip:", hsv_to_rgb_pixel(*rgb_to_hsv_pixel(255, 200, 100)))

colors = {"red": (255, 0, 0), "yellow": (255, 255, 0), "green": (0, 255, 0),
          "cyan": (0, 255, 255), "blue": (0, 0, 255), "magenta": (255, 0, 255),
          "gray": (128, 128, 128), "black": (0, 0, 0), "lecture": (255, 200, 100)}
rows = []
for name, rgb in colors.items():
    H, S, V = rgb_to_hsv_pixel(*rgb)
    cv = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0].tolist()
    rows.append([name, rgb, round(H, 2), round(S, 3), round(V, 3), hsv_to_rgb_pixel(H, S, V), cv])
print(pd.DataFrame(rows, columns=["color", "RGB", "H", "S", "V", "back", "OpenCV"]).to_string(index=False))


# ---------------- Task 2: Which format, at what cost? ----------------

block = np.array([[[100, 150, 200], [120, 160, 210]],
                  [[90, 140, 190], [110, 155, 205]]], dtype=np.uint8)
s = subsample(rgb2ycbcr(block), 4, 2, 0)
print("4:2:0 Cb:", s[..., 1].round(1).tolist(), " Cr:", s[..., 2].round(1).tolist())
s = subsample(rgb2ycbcr(block.reshape(1, 4, 3)), 4, 1, 1)
print("4:1:1 Cb:", s[..., 1].round(1).tolist(), " Cr:", s[..., 2].round(1).tolist())

fmts = [(4, 4, 4), (4, 2, 2), (4, 2, 0), (4, 1, 1), (4, 4, 0)]
ycc_img = rgb2ycbcr(img)
rows = []
for J, a, b in fmts:
    back = ycbcr2rgb(subsample(ycc_img, J, a, b))
    rows.append([f"{J}:{a}:{b}", round((2 * J + 2 * (a + b)) / (6 * J), 3), round(psnr(img, back), 2)])
print(pd.DataFrame(rows, columns=["format", "data kept", "PSNR (dB)"]).to_string(index=False))

txt = np.full((64, 256, 3), (30, 60, 200), np.uint8)
cv2.putText(txt, "COLOR", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (230, 40, 40), 2)

fig, ax = plt.subplots(2, 3, figsize=(12, 4.6))
ax[0, 0].imshow(txt[8:56, 8:104], interpolation="nearest")
ax[0, 0].set_title("original")
for a, (J, b_, c_) in zip(ax.ravel()[1:], fmts):
    out = ycbcr2rgb(subsample(rgb2ycbcr(txt), J, b_, c_))
    a.imshow(out[8:56, 8:104], interpolation="nearest")
    a.set_title(f"{J}:{b_}:{c_} ({psnr(txt, out):.1f} dB)")
for a in ax.ravel():
    a.axis("off")
plt.show()


# ---------------- Task 3: CMYK ----------------

def cmyk2rgb(cmyk):
    C, M, Y, K = [cmyk[..., i] for i in range(4)]
    rgb = np.stack([(1 - C) * (1 - K), (1 - M) * (1 - K), (1 - Y) * (1 - K)], axis=2)
    return np.round(255 * rgb).astype(np.uint8)

print("lecture example:", cmyk2rgb(np.array([[[0.50, 0.25, 0.0, 0.216]]]))[0, 0].tolist())
cmyk = rgb2cmyk(img)
print("round trip, largest error:", np.abs(cmyk2rgb(cmyk).astype(int) - img).max())

ink4 = cmyk.sum(axis=2).mean()
ink3 = (1 - img / 255).sum(axis=2).mean()
print(f"ink with CMYK: {ink4:.3f}")
print(f"ink with CMY only: {ink3:.3f}")
print(f"K saves: {100 * (ink3 - ink4) / ink3:.0f}%")

plates = [np.round(255 * (1 - cmyk[..., k])).astype(np.uint8) for k in range(4)]   # dark = more ink
show_row(plates, ["C", "M", "Y", "K"])


# ---------------- Task 4: recolor(img) ----------------

hsv = rgb2hsv(img)
H, S = hsv[..., 0], hsv[..., 1]
suit = (slice(380, 480), slice(120, 220))
face = (slice(110, 200), slice(190, 280))
print("suit hue (10, 25, 50 %):", np.percentile(H[suit], [10, 25, 50]).round(1))
orange = (H >= 5) & (H <= 40)
print(f"median S of the suit: {np.median(S[suit][orange[suit]]):.2f}")
print(f"median S of the face: {np.median(S[face]):.2f}")

def recolor(img, target=215, use_s=True, use_pos=True):
    hsv = rgb2hsv(img)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (H >= 5) & (H <= 40)              # orange
    if use_s:
        mask &= (S > 0.4) & (V > 0.2)        # vivid, not too dark
    if use_pos:
        rows, cols = np.indices(H.shape)
        mask &= rows > 220                   # below face and hair
    hsv[..., 0] = np.where(mask, (H + target - 15) % 360, H)    # suit hue is ~15
    return hsv2rgb(hsv)

v1 = recolor(img, use_s=False, use_pos=False)
v2 = recolor(img, use_pos=False)
v3 = recolor(img)
for name, v in [("1)", v1), ("2)", v2), ("3)", v3)]:
    print(name, end=" ")
    check(v)
show_row([img, v1, v2, v3], ["original", "hue only", "+ S, V", "+ position"])
show_row([recolor(img, 120), recolor(img, 290)], ["target = 120", "target = 290"])
