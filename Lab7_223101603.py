# Lab 07 - Filters in Depth and Template Matching
# CSE383 Computer Vision | Fall 2026
# Malak Taima - 223101603


# ---------------- Setup ----------------

import time
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.signal import correlate2d, convolve2d
from skimage import data

I = data.camera().astype(float)
np.set_printoptions(precision=4, suppress=True, linewidth=120)

def show_row(images, titles, size=3.5, cmap="gray"):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size))
    for a, img, t in zip(ax, images, titles):
        a.imshow(img, cmap=cmap)
        a.set_title(t)
        a.axis("off")
    plt.show()

def psnr(ref, test):
    mse = np.mean((np.asarray(ref, float) - np.asarray(test, float)) ** 2)
    return np.inf if mse == 0 else 10 * np.log10(255 ** 2 / mse)


# ---------------- Task 1: Correlation, convolution, borders ----------------

img = np.array([[10, 20, 10, 15, 5],
                [5, 10, 15, 10, 0],
                [20, 10, 20, 15, 5],
                [10, 5, 0, 0, 10],
                [10, 20, 15, 0, 10]], dtype=float)
K = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5]], dtype=float)
print("correlation at centre:", ndi.correlate(img, K, mode="constant")[2, 2])
print("convolution at centre:", ndi.convolve(img, K, mode="constant")[2, 2])

imp = np.zeros((5, 5))
imp[2, 2] = 1
imp[4, 4] = 10
print("correlation:\n", ndi.correlate(imp, K, mode="constant"))
print("convolution:\n", ndi.convolve(imp, K, mode="constant"))

b = np.array([[2, 15, 10, 20, 10], [0, 0, 10, 15, 10], [5, 20, 10, 10, 15]], float)
print("box output at (1, 2):", ndi.correlate(b, np.ones((3, 3)) / 9)[1, 2].round(2))

for mode in ["full", "same", "valid"]:
    print(mode, correlate2d(I, np.ones((7, 7)) / 49, mode=mode).shape)

box15 = np.ones((15, 15)) / 225
show_row([ndi.correlate(I, box15, mode="constant"), ndi.correlate(I, box15, mode="nearest")],
         ["constant", "nearest"], size=4)


# ---------------- Task 2: Properties, separability, Gaussian ----------------

rng = np.random.default_rng(7)
A, A2, k = I[:64, :64], I[64:128, :64], 3.0
b1 = rng.random((3, 3))
b2 = rng.random((5, 5))
e = np.zeros((3, 3))
e[1, 1] = 1
print("commutative:", np.allclose(convolve2d(b1, b2), convolve2d(b2, b1)))
print("associative:", np.allclose(convolve2d(convolve2d(A, b1), b2), convolve2d(A, convolve2d(b1, b2))))
print("identity:", np.allclose(convolve2d(A, e, mode="same"), A))
print("linearity:", np.allclose(convolve2d(A + A2, b1), convolve2d(A, b1) + convolve2d(A2, b1))
      and np.allclose(convolve2d(k * A, b1), k * convolve2d(A, b1)))

patch = np.array([[2, 3, 3], [3, 5, 5], [4, 4, 6]], float)
v = h = np.array([1, 2, 1], float)
print("one 3x3 sum:", (np.outer(v, h) * patch).sum())
print("rows first:", patch @ h, "-> then the column:", v @ (patch @ h))

def gauss_kernel(size, sigma):
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)

G2 = gauss_kernel(31, 5.0)
G2 /= G2.sum()
g1 = G2.sum(axis=0)
t0 = time.perf_counter()
full2d = ndi.correlate(I, G2)
t1 = time.perf_counter()
sep = ndi.correlate1d(ndi.correlate1d(I, g1, axis=0), g1, axis=1)
t2 = time.perf_counter()
print(f"2-D: {t1 - t0:.3f} s (961 mult/pixel)")
print(f"separable: {t2 - t1:.4f} s (62 mult/pixel) -> {(t1 - t0) / (t2 - t1):.0f}x faster")
print("same result:", np.allclose(full2d, sep))

for sigma in [1, 2, 3]:
    n = 2 * int(np.ceil(3 * sigma)) + 1
    print(f"sigma {sigma}: 3x3 sum = {gauss_kernel(3, sigma).sum():.4f}, "
          f"{n}x{n} sum = {gauss_kernel(n, sigma).sum():.4f}")

twice = ndi.gaussian_filter(ndi.gaussian_filter(I, 2), 2)
once = ndi.gaussian_filter(I, 2 * np.sqrt(2))
print("largest difference away from borders:", np.abs(twice - once)[20:-20, 20:-20].max().round(4))


# ---------------- Task 3: Order statistics ----------------

m = np.array([[97, 103, 83, 82, 81],
              [98, 103, 105, 108, 97],
              [99, 255, 102, 101, 95],
              [101, 103, 107, 255, 93],
              [93, 101, 112, 108, 107]], dtype=float)
print("median at the orange pixel:", ndi.median_filter(m, size=3)[2, 2])
q = np.array([[5, 6, 7, 8], [0, 6, 7, 8], [5, 6, 15, 8], [5, 6, 7, 8]], dtype=float)
print("zero padding:\n", ndi.median_filter(q, size=3, mode="constant", cval=0))
print("replicate padding:\n", ndi.median_filter(q, size=3, mode="nearest"))

W = np.array([[1, 2, 1], [2, 3, 2], [1, 2, 1]])
def weighted_median(window):
    return np.median(np.repeat(window, W.ravel()))
win = np.array([[3, 7, 2], [1, 0, 0], [9, 5, 8]])
print("15 sorted values:", np.sort(np.repeat(win.ravel(), W.ravel())))
print("weighted median:", weighted_median(win.ravel()))

rng = np.random.default_rng(7)
salt = I.copy()
salt[rng.random(I.shape) < 0.05] = 255
pepper = I.copy()
pepper[rng.random(I.shape) < 0.05] = 0
filters = {"minimum 3x3": ndi.minimum_filter, "maximum 3x3": ndi.maximum_filter, "median 3x3": ndi.median_filter}
table = pd.DataFrame({"salt": [round(psnr(I, fn(salt, 3)), 1) for fn in filters.values()],
                      "pepper": [round(psnr(I, fn(pepper, 3)), 1) for fn in filters.values()]},
                     index=filters.keys())
print(table)
z = (slice(300, 480), slice(200, 360))
show_row([salt, ndi.minimum_filter(salt, 3), pepper, ndi.maximum_filter(pepper, 3)],
         ["salt", "minimum", "pepper", "maximum"], size=3)
show_row([I[z], ndi.minimum_filter(I, 7)[z]], ["tripod", "7x7 minimum"], size=4)

rng = np.random.default_rng(383)
sp = I.copy()
r = rng.random(I.shape)
sp[r < 0.125] = 0
sp[r > 0.875] = 255
m1 = ndi.median_filter(sp, 3)
m3 = ndi.median_filter(ndi.median_filter(m1, 3), 3)
m7 = ndi.median_filter(sp, 7)
rows = []
for name, im in [("noisy", sp), ("one 3x3", m1), ("three 3x3", m3), ("one 7x7", m7)]:
    rows.append([name, round(psnr(I, im), 2), int((np.abs(im - I) > 100).sum())])
print(pd.DataFrame(rows, columns=["", "PSNR (dB)", "impulses left"]).to_string(index=False))


# ---------------- Task 4: Find all three copies ----------------

# given cell
tpl = data.camera()[90:150, 200:250]
scene = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY)
_rng = np.random.default_rng(383)
_spots = [(300, 330, 0.6, 70), (60, 400, 1.2, -30), (380, 40, 0.35, 150)]
for _r, _c, _a, _b in _spots:
    _p = _a * tpl.astype(float) + _b + _rng.normal(0, 6, tpl.shape)
    scene[_r:_r + 60, _c:_c + 50] = np.clip(_p, 0, 255).astype(np.uint8)

def check_found(found):
    hits = sum(any(abs(r - R) <= 3 and abs(c - C) <= 3 for r, c in found) for R, C, _, _ in _spots)
    ok = hits == 3 and len(found) == 3
    print(f"found {hits}/3 copies, {len(found) - hits} false alarms -> {'PASS' if ok else 'not yet'}")

def ncc_at(scene, tpl, i, j, zero_mean=False):
    f = tpl.astype(float).ravel()
    t = scene[i:i + tpl.shape[0], j:j + tpl.shape[1]].astype(float).ravel()
    if zero_mean:
        f, t = f - f.mean(), t - t.mean()
    return (f @ t) / (np.linalg.norm(f) * np.linalg.norm(t))

R1 = cv2.matchTemplate(scene, tpl, cv2.TM_CCORR_NORMED)
R2 = cv2.matchTemplate(scene, tpl, cv2.TM_CCOEFF_NORMED)
for i, j in [(0, 0), (300, 330), (200, 100)]:
    print(f"({i}, {j}): NCC {ncc_at(scene, tpl, i, j):.4f} / OpenCV {R1[i, j]:.4f}   "
          f"zero-mean {ncc_at(scene, tpl, i, j, True):.4f} / OpenCV {R2[i, j]:.4f}")

R0 = cv2.matchTemplate(scene, tpl, cv2.TM_CCORR)
print("max of TM_CCORR at (row, col) =", [int(v) for v in np.unravel_index(np.argmax(R0), R0.shape)])
show_row([R0, R1, R2], ["TM_CCORR", "TM_CCORR_NORMED", "TM_CCOEFF_NORMED"], cmap="jet")

def find_peaks(R, thr):
    peaks = (R == ndi.maximum_filter(R, size=40)) & (R > thr)
    return [tuple(p) for p in np.argwhere(peaks).tolist()]

for thr in [0.80, 0.85, 0.90]:
    print(f"threshold {thr}: CCORR_NORMED {len(find_peaks(R1, thr))} peaks, "
          f"CCOEFF_NORMED {len(find_peaks(R2, thr))} peaks")
found = find_peaks(R2, 0.85)
print("found:", found)
check_found(found)

boxes = cv2.cvtColor(scene, cv2.COLOR_GRAY2RGB)
for r, c in found:
    cv2.rectangle(boxes, (c, r), (c + 50, r + 60), (255, 0, 0), 3)
plt.figure(figsize=(5, 5))
plt.imshow(boxes)
plt.axis("off")
plt.show()

far = np.ones_like(R1, bool)
for r, c, _, _ in _spots:
    far[max(r - 20, 0):r + 21, max(c - 20, 0):c + 21] = False
for name, R in [("CCORR_NORMED", R1), ("CCOEFF_NORMED", R2)]:
    print(f"{name} at the copies: {[round(float(R[r, c]), 3) for r, c, _, _ in _spots]}")
    print(f"{name} best elsewhere: {R[far].max():.3f}")

# bonus
rot = np.ascontiguousarray(np.rot90(tpl))
big = cv2.resize(tpl, None, fx=1.2, fy=1.2)
print(f"rotated 90: best score {cv2.matchTemplate(scene, rot, cv2.TM_CCOEFF_NORMED).max():.3f}")
print(f"enlarged 20%: best score {cv2.matchTemplate(scene, big, cv2.TM_CCOEFF_NORMED).max():.3f}")
