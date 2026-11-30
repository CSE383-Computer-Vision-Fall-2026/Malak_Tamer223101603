# Lab 04 - Build a Camera in Python
# CSE383 Computer Vision | Fall 2026
# Malak Taima - 223101603


# ---------------- Setup (given helpers) ----------------

import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from skimage import data

def show_row(images, titles, size=3.5):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size))
    for a, img, t in zip(ax, images, titles):
        a.imshow(img, cmap="gray" if img.ndim == 2 else None)
        a.set_title(t)
        a.axis("off")
    plt.show()

def psnr(ref, test):
    mse = np.mean((ref.astype(float) - test.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)

# Part A
def project(P, f):
    return np.stack([f * P[:, 0] / P[:, 2], f * P[:, 1] / P[:, 2]], axis=1)

cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (4, 6)], float)
edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(cube[i] != cube[j]) == 1]

def draw(P2, ax, title):
    for i, j in edges:
        ax.plot(*P2[[i, j]].T, "b-")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)

# Part B (camera, do not change)
def add_card(img, value=200, size=48):
    out = img.copy()
    out[8:8 + size, 8:8 + size] = value
    return out

CARD = (slice(8, 56), slice(8, 56))
CARD_LINEAR = (200 / 255) ** 2.2

def capture(scene_lin, light, exposure=1.0, iso=100, bits=10, seed=0):
    rng = np.random.default_rng(seed)
    rad = scene_lin * light * exposure
    h, w, _ = rad.shape
    bayer = np.zeros((h, w))
    bayer[0::2, 0::2] = rad[0::2, 0::2, 0]
    bayer[0::2, 1::2] = rad[0::2, 1::2, 1]
    bayer[1::2, 0::2] = rad[1::2, 0::2, 1]
    bayer[1::2, 1::2] = rad[1::2, 1::2, 2]
    e = bayer * 1000
    e = rng.normal(e, np.sqrt(np.maximum(e, 0)) + 2)
    signal = e / 1000 * (iso / 100)
    full = 2 ** bits - 1
    return np.clip(np.round(signal * full), 0, full).astype(np.uint16)

scene = add_card(data.astronaut())
scene_lin = (scene / 255.0) ** 2.2
tungsten = np.array([1.0, 0.8, 0.5])
raw = capture(scene_lin, tungsten)

# Part C
def demosaic(raw, bits=10):
    return cv2.cvtColor(raw, cv2.COLOR_BayerBG2RGB).astype(float) / (2 ** bits - 1)

def gray_world(rgb):
    means = rgb.reshape(-1, 3).mean(axis=0)
    return np.clip(rgb * means.mean() / means, 0, 1)

def gray_card(rgb):
    card = rgb[CARD].reshape(-1, 3).mean(axis=0)
    return np.clip(rgb * CARD_LINEAR / card, 0, 1)

def to_srgb(rgb):
    return np.round(255 * np.clip(rgb, 0, 1) ** (1 / 2.2)).astype(np.uint8)


# ---------------- Task 1: Perspective ----------------

f, H, Z = 0.050, 1.8, 10.0     # metres
h = f * H / Z
print(f"height on sensor: {h * 1000:.1f} mm = {h / 4e-6:.0f} pixels")

for Y in [-1.5, -3.0, 2.0]:
    rails = np.array([[-0.75, Y, 1e6], [0.75, Y, 1e6]])    # Z very large
    print(f"Y = {Y}: rails meet at", (project(rails, 1.0).round(5) + 0.0).tolist())

fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
draw(project(cube, 1), ax[0], "f = 1")
draw(project(cube + [0, 0, 4], 2), ax[1], "Z + 4, f = 2")
plt.show()
print("front half-width:", 1 / 4, "->", 2 / 8)
print("back half-width:", round(1 / 6, 3), "->", 2 / 10)


# ---------------- Task 2: ISO and noise ----------------

raws = {iso: capture(scene_lin, tungsten, exposure=100 / iso, iso=iso) for iso in [100, 800, 3200]}
show_row([raws[i] / 1023 for i in raws], [f"ISO {i}" for i in raws])
z = (slice(150, 280), slice(180, 310))
show_row([raws[i][z] / 1023 for i in raws], [f"ISO {i} zoom" for i in raws])

for iso, r in raws.items():
    red = r[8:56:2, 8:56:2].astype(float)    # red pixels of the gray card
    print(f"ISO {iso}: mean {red.mean():.0f}, noise std {red.std():.1f}")

print("RAW 10 bits:", 512 * 512 * 10 // 8, "bytes")
print("8-bit RGB:", 512 * 512 * 3, "bytes")


# ---------------- Task 3: Develop the astronaut ----------------

lin = demosaic(raw)
print("mean of scene_lin (R, G, B):", scene_lin.reshape(-1, 3).mean(axis=0).round(3))
print(f"demosaic only: {psnr(scene, to_srgb(lin)):.2f} dB")
print(f"gray world: {psnr(scene, to_srgb(gray_world(lin))):.2f} dB")
print(f"gray card: {psnr(scene, to_srgb(gray_card(lin))):.2f} dB")

no_gamma = np.round(255 * gray_card(lin)).astype(np.uint8)
print(f"no gamma: {psnr(scene, no_gamma):.2f} dB")
show_row([to_srgb(gray_world(lin)), to_srgb(gray_card(lin)), no_gamma],
         ["gray world", "gray card", "no gamma"])

img = to_srgb(gray_card(lin))
bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
rows = []
for q in [95, 75, 30, 5]:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    back = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    rows.append([q, round(len(buf) / 1024, 1), round(psnr(img, back), 1), round(img.nbytes / len(buf), 1)])
print(pd.DataFrame(rows, columns=["quality", "size (KB)", "PSNR (dB)", "times smaller"]))
print(f"uncompressed: {img.nbytes / 1024:.1f} KB")


# ---------------- Task 4: Chroma subsampling ----------------

ycc = cv2.cvtColor(scene, cv2.COLOR_RGB2YCrCb)

def blur_channels(ycc, channels, k=21):
    out = ycc.copy()
    for c in channels:
        out[:, :, c] = cv2.GaussianBlur(out[:, :, c], (k, k), 0)
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2RGB)

blur_Y = blur_channels(ycc, [0])
blur_CrCb = blur_channels(ycc, [1, 2])
print(f"blur Y: {psnr(scene, blur_Y):.2f} dB")
print(f"blur Cr, Cb: {psnr(scene, blur_CrCb):.2f} dB")
show_row([scene, blur_Y, blur_CrCb], ["original", "blur Y", "blur Cr, Cb"], size=4.5)

sub = ycc.copy()    # 4:2:0
for c in [1, 2]:
    small = cv2.resize(ycc[:, :, c], (256, 256), interpolation=cv2.INTER_AREA)
    sub[:, :, c] = cv2.resize(small, (512, 512), interpolation=cv2.INTER_LINEAR)
print(f"4:2:0 PSNR: {psnr(scene, cv2.cvtColor(sub, cv2.COLOR_YCrCb2RGB)):.2f} dB")
print("fraction kept:", (512 * 512 + 2 * 256 * 256) / (3 * 512 * 512))


# ---------------- Task 5: develop(raw) ----------------

# given cell
coffee = add_card(data.coffee())
shade = np.array([0.55, 0.8, 1.0])
raw_mc = capture((coffee / 255.0) ** 2.2, shade, exposure=0.05, iso=800, seed=4)
straight = to_srgb(demosaic(raw_mc))
print(f"Straight from the sensor: {psnr(coffee, straight):.2f} dB")

def develop(raw):
    img = to_srgb(gray_card(demosaic(raw)))    # demosaic, white balance, gamma
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(float)
    ycc[..., 0] = cv2.GaussianBlur(ycc[..., 0], (0, 0), 1.3)    # light blur on Y
    for c in (1, 2):
        ycc[..., c] = cv2.GaussianBlur(ycc[..., c], (0, 0), 4)  # strong blur on color
    ycc = np.clip(np.round(ycc), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)

lin_mc = demosaic(raw_mc)
wb = gray_card(lin_mc)
print(f"demosaic: {psnr(coffee, to_srgb(lin_mc)):.2f} dB")
print(f"gray world instead: {psnr(coffee, to_srgb(gray_world(lin_mc))):.2f} dB")
print(f"+ gray card: {psnr(coffee, to_srgb(wb)):.2f} dB")
print(f"blur before gamma: {psnr(coffee, to_srgb(cv2.GaussianBlur(wb, (0, 0), 2))):.2f} dB")
print(f"blur after gamma: {psnr(coffee, cv2.GaussianBlur(to_srgb(wb), (0, 0), 2)):.2f} dB")
result = develop(raw_mc)
print(f"+ YCrCb denoise (develop): {psnr(coffee, result):.2f} dB")

show_row([straight, result], ["straight", "develop"], size=5)
