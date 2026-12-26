# Lab 08 - Edge Detection with Gradients
# CSE383 Computer Vision | Fall 2026
# Malak Taima - 223101603


# ---------------- Setup ----------------

import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import data

I = data.camera().astype(float)
np.set_printoptions(precision=3, suppress=True, linewidth=120)

def show_row(images, titles, size=3.5, cmap="gray"):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size))
    for a, img, t in zip(ax, images, titles):
        a.imshow(img, cmap=cmap)
        a.set_title(t)
        a.axis("off")
    plt.show()

def show_signals(signals, titles, width=10, height=1.6):
    fig, ax = plt.subplots(len(signals), 1, sharex=True, figsize=(width, height * len(signals)))
    for a, s, t in zip(ax, signals, titles):
        a.plot(s, lw=1)
        a.set_ylabel(t)
        a.grid(alpha=0.3)
    plt.show()

def gauss1d(s):
    t = np.arange(-int(np.ceil(4 * s)), int(np.ceil(4 * s)) + 1)
    g = np.exp(-t ** 2 / (2 * s ** 2))
    g /= g.sum()
    return g, -t / s ** 2 * g

def grad_masks(c):
    Mx = np.array([[-1, 0, 1], [-c, 0, c], [-1, 0, 1]], float)
    My = np.array([[-1, -c, -1], [0, 0, 0], [1, c, 1]], float)
    return Mx, My

ROBERTS = (np.array([[1, 0], [0, -1]], float), np.array([[0, 1], [-1, 0]], float))

def gradient(img, masks):
    Mx, My = masks
    return ndi.correlate(img, Mx, mode="nearest"), ndi.correlate(img, My, mode="nearest")


# ---------------- Task 1: Derivatives by hand and in code ----------------

row = np.array([5, 5, 4, 3, 2, 1, 0, 0, 0, 6, 0, 0, 0, 0,
                1, 3, 1, 0, 0, 0, 0, 7, 7, 7, 7], dtype=float)
print("f(x) - f(x+1):", (row[:-1] - row[1:]).astype(int).tolist())

fwd = np.diff(row)
print("forward f':", fwd.astype(int).tolist())
print("|f'| > 2 at x =", np.flatnonzero(np.abs(fwd) > 2).tolist(),
      " values", fwd[np.abs(fwd) > 2].astype(int).tolist())

def zero_crossings(d2, thr, max_zeros=1):
    """(position, slope) of sign changes with up to max_zeros zeros in between."""
    d2 = np.asarray(d2, float)
    nz = np.flatnonzero(d2)
    out = []
    for i, j in zip(nz[:-1], nz[1:]):
        zeros = j - i - 1
        slope = abs(d2[i] - d2[j])
        if d2[i] * d2[j] < 0 and zeros <= max_zeros and slope > thr:
            pos = i if zeros == 0 else (i + j) // 2
            out.append((int(pos), float(slope)))
    return out

signals = {"step up": [12] * 5 + [24] * 5, "step down": [24] * 5 + [12] * 5,
           "ramp": [12, 12, 12, 12, 15, 18, 21, 24, 24, 24],
           "roof": [12, 12, 12, 12, 24, 12, 12, 12, 12, 12],
           "10 / 20": [10] * 5 + [20] * 4}
for name, s in signals.items():
    d2 = ndi.correlate1d(np.array(s, float), [1, -2, 1], mode="nearest")
    print(f"{name}: f'' = {d2.astype(int).tolist()}")
    print(f"   crossings: {zero_crossings(d2, 0)}   any run of 0s: {zero_crossings(d2, 0, max_zeros=len(d2))}")


# ---------------- Task 2: How much should we blur? ----------------

rng = np.random.default_rng(383)
x = np.arange(2000)
f = 0.5 * (1 + np.tanh((x - 1000) / 6)) + rng.normal(0, 0.1, x.size)
print("raw derivative: strongest |f'| at x =", np.argmax(np.abs(np.diff(f))))

g, dg = gauss1d(50)
print("len(g) =", len(g))
print("2000 samples: two passes =", 2000 * len(g) + 2000 * 2, " one pass =", 2000 * len(dg))
px = 512 * 512
print("512x512, 15x15 kernel: two passes =", px * (15 * 15 + 2), " one pass =", px * 15 * 15, " saved =", px * 2)

rows = []
for s in [1, 3, 10, 30, 100]:
    r = ndi.convolve1d(f, gauss1d(s)[1], mode="nearest")
    rows.append([s, int(np.argmax(np.abs(r))), round(np.abs(r).max() / r[200:800].std(), 1)])
print(pd.DataFrame(rows, columns=["sigma", "strongest at", "max / std"]).to_string(index=False))

b = np.zeros(2000)
b[980:1020] = 1
b = b + np.random.default_rng(383).normal(0, 0.1, 2000)
rows, curves = [], []
for s in [3, 10, 20, 40, 80]:
    r = ndi.convolve1d(b, gauss1d(s)[1], mode="nearest")
    rows.append([s, int(np.argmax(r)), int(np.argmin(r)), round(r.max(), 4)])
    curves.append(r[850:1150])
print(pd.DataFrame(rows, columns=["sigma", "argmax", "argmin", "r.max()"]).to_string(index=False))
show_signals([curves[0], curves[2], curves[4]], ["sigma 3", "sigma 20", "sigma 80"])

s = 10
t = np.arange(-40, 41)
g = np.exp(-t ** 2 / (2 * s ** 2))
g /= g.sum()
d2g = (t ** 2 / s ** 4 - 1 / s ** 2) * g
r2 = ndi.convolve1d(f, d2g, mode="nearest")
print("crossings with thr = 0:", len(zero_crossings(r2, 0)))
print("crossings with thr = 1.5e-4:", zero_crossings(r2, 1.5e-4))


# ---------------- Task 3: Points, operators and direction ----------------

def make_blade(defect=True, noise=True):
    rng = np.random.default_rng(383)
    yy, xx = np.mgrid[0:256, 0:256].astype(float)
    blade = (90 + 60 * np.exp(-((xx - 0.35 * yy - 60) / 18) ** 2)
             + 50 * np.exp(-((xx - 0.35 * yy - 120) / 10) ** 2) + 0.25 * yy)
    n = rng.normal(0, 3, blade.shape)
    if noise:
        blade += n
    if defect:
        blade[90, 170] += 45
    return blade

P = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], float)
blade = make_blade()
R = np.abs(ndi.correlate(blade, P, mode="nearest"))
for k in [0.9, 0.5, 0.3, 0.25, 0.2]:
    print(f"threshold {k} x max: {(R > k * R.max()).sum()} points")
print("found at:", np.argwhere(R > 0.9 * R.max()).tolist())
show_row([blade, R, R > 0.25 * R.max()], ["X-ray", "|R|", "> 0.25 max"], size=3)
print(f"no defect: max |R| = {np.abs(ndi.correlate(make_blade(defect=False), P, mode='nearest')).max():.1f}")
print(f"no defect, no noise: max |R| = "
      f"{np.abs(ndi.correlate(make_blade(defect=False, noise=False), P, mode='nearest')).max():.1f}")

sq = np.full((128, 128), 80.)
sq[32:96, 32:96] = 160
sq += np.random.default_rng(383).normal(0, 10, sq.shape)
border = np.zeros(sq.shape, bool)
border[31:97, 31:97] = True
border[34:94, 34:94] = False
rows = []
for name, masks in [("Roberts", ROBERTS), ("Prewitt", grad_masks(1)), ("Sobel", grad_masks(2))]:
    mag = np.hypot(*gradient(sq, masks))
    rows.append([name, round(mag[border].mean() / mag[45:83, 45:83].mean(), 2)])
print(pd.DataFrame(rows, columns=["operator", "border / inside"]).to_string(index=False))

circ = np.zeros((256, 256))
cv2.circle(circ, (128, 128), 70, 255, -1)
circ = cv2.GaussianBlur(circ, (0, 0), 1.5)
gx, gy = gradient(circ, grad_masks(2))
mag = np.hypot(gx, gy)
edge = mag > 0.5 * mag.max()
ratio = (np.abs(gx) + np.abs(gy))[edge] / mag[edge]
ang = np.degrees(np.arctan2(-gy, gx))[edge]
print(f"L1 / L2: smallest {ratio.min():.3f} at {ang[np.argmin(ratio)]:.0f} deg, "
      f"largest {ratio.max():.3f} at {ang[np.argmax(ratio)]:.0f} deg")

def direction_colours(gx, gy, keep):
    theta = np.degrees(np.arctan2(-gy, gx)) % 180
    hsv = np.zeros(gx.shape + (3,), np.uint8)
    hsv[..., 0] = theta.astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.where(keep, 255, 0)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

gx, gy = gradient(I, grad_masks(2))
mag = np.hypot(gx, gy)
plt.figure(figsize=(6, 6))
plt.imshow(direction_colours(gx, gy, mag > np.percentile(mag, 90)))
plt.title("edge direction")
plt.axis("off")
plt.show()


# ---------------- Task 4: Pass the edge test ----------------

# given cell
_lab = np.zeros((300, 300), np.uint8)
cv2.rectangle(_lab, (30, 30), (130, 130), 1, -1)
cv2.circle(_lab, (120, 170), 65, 2, -1)
cv2.circle(_lab, (70, 240), 30, 3, -1)
cv2.putText(_lab, "5", (170, 250), cv2.FONT_HERSHEY_SIMPLEX, 7, 4, thickness=22)
_clean = np.array([60, 140, 105, 190, 230], float)[_lab]
scene = np.clip(_clean + np.random.default_rng(383).normal(0, 45, _lab.shape), 0, 255).astype(np.uint8)
_gt = ndi.maximum_filter(_lab, 3) != ndi.minimum_filter(_lab, 3)

def check_edges(E, quiet=False):
    E = np.asarray(E, bool)
    k = np.ones((3, 3), bool)
    precision = (E & ndi.binary_dilation(_gt, k)).sum() / max(E.sum(), 1)
    recall = (_gt & ndi.binary_dilation(E, k)).sum() / _gt.sum()
    F1 = 2 * precision * recall / max(precision + recall, 1e-12)
    if not quiet:
        print(f"precision {precision:.3f} recall {recall:.3f} F1 {F1:.3f}"
              f" -> {'PASS' if F1 >= 0.90 else 'not yet (need F1 >= 0.90)'}")
    return F1

def my_edges(img, sigma, T, c=2):
    f = img.astype(float)
    if sigma > 0:
        f = ndi.gaussian_filter(f, sigma)            # 1) smooth
    Mx, My = grad_masks(c)
    fx = ndi.correlate(f, Mx, mode="nearest")        # 2) f_x
    fy = ndi.correlate(f, My, mode="nearest")        # 3) f_y
    mag = np.abs(fx) + np.abs(fy)                    # 4) |f_x| + |f_y|
    theta = np.arctan2(-fy, fx)                      # 5) direction
    E = mag > T                                      # 6) threshold
    return E, mag, theta

def best_for(sigma, ps):
    mag = my_edges(scene, sigma, 0)[1]
    return max((check_edges(mag > np.percentile(mag, p), quiet=True), p) for p in ps)

F0, p0 = best_for(0, range(80, 99))
print(f"sigma = 0: best F1 {F0:.3f} at p = {p0}")
mag0 = my_edges(scene, 0, 0)[1]
E0 = mag0 > np.percentile(mag0, p0)

rows, best = [], (0, None, None)
for s in [0.5, 1, 1.5, 2, 3, 4]:
    F, p = best_for(s, range(80, 99))
    rows.append([s, p, round(F, 3)])
    if F > best[0]:
        best = (F, s, p)
print(pd.DataFrame(rows, columns=["sigma", "best p", "best F1"]).to_string(index=False))
F, s, p = best
print(f"best: sigma = {s}, p = {p}, F1 = {F:.3f}")
_, mag, theta = my_edges(scene, s, 0)
E = mag > np.percentile(mag, p)
check_edges(E)
show_row([scene, E0, E, _gt], ["scene", "sigma = 0", f"sigma {s}, p {p}", "target"], size=3)

plt.figure(figsize=(5, 5))
plt.imshow(direction_colours(np.cos(theta), -np.sin(theta), E))
plt.title("best edges by direction")
plt.axis("off")
plt.show()

# bonus: thinning
def thin(mag, theta):
    ang = (np.round(np.degrees(theta) / 45) * 45) % 180
    m = np.pad(mag, 1)
    H, W = mag.shape
    out = np.zeros(mag.shape, bool)
    steps = {0: ((0, 1), (0, -1)), 45: ((-1, 1), (1, -1)),
             90: ((-1, 0), (1, 0)), 135: ((-1, -1), (1, 1))}
    for a, ((r1, c1), (r2, c2)) in steps.items():
        n1 = m[1 + r1:1 + r1 + H, 1 + c1:1 + c1 + W]
        n2 = m[1 + r2:1 + r2 + H, 1 + c2:1 + c2 + W]
        out |= (ang == a) & (mag >= n1) & (mag >= n2)
    return out

bestT = (0, None, None)
for s in [1, 1.5, 2, 2.5, 3, 4]:
    _, mag, theta = my_edges(scene, s, 0)
    thin_map = thin(mag, theta)
    for p in range(50, 99):
        Ft = check_edges(thin_map & (mag > np.percentile(mag, p)), quiet=True)
        if Ft > bestT[0]:
            bestT = (Ft, s, p)
Ft, s, p = bestT
print(f"thinned best: sigma = {s}, p = {p}, F1 = {Ft:.3f}")
_, mag, theta = my_edges(scene, s, 0)
Et = thin(mag, theta) & (mag > np.percentile(mag, p))
check_edges(Et)
show_row([Et, _gt], ["thinned", "target"], size=4)
