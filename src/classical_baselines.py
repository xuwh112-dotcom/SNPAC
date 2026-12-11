#!/usr/bin/env python3
"""Classical thresholding and active-contour baselines."""
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import morphological_chan_vese
from skimage.exposure import equalize_adapthist
from skimage.morphology import disk as morph_disk, closing

def otsu_1d(vals):
    h, edges = np.histogram(vals, bins=256, range=(0.0, 1.0))
    centers = (edges[:-1] + edges[1:]) / 2.0
    w = np.cumsum(h, dtype=float)
    moment = np.cumsum(h * centers)
    denom = w[:-1] * (w[-1] - w[:-1])
    score = np.divide((moment[-1] * w[:-1] - moment[:-1] * w[-1]) ** 2, denom, out=np.zeros(255), where=denom > 0)
    return float(edges[int(np.argmax(score)) + 1])

def clean_lcc(mask):
    m = mask.astype(bool)
    labels, n = ndi.label(m, structure=np.ones((3, 3), dtype=bool))
    if not n:
        return m
    counts = np.bincount(labels.ravel()); counts[0] = 0
    return ndi.binary_fill_holes(labels == int(np.argmax(counts)))

def run_morph_acwe(img, init_mask, num_iter=100, smoothing=1):
    m = morphological_chan_vese(img, num_iter=num_iter, init_level_set=init_mask.astype(np.int8), smoothing=smoothing).astype(bool)
    if m.any() and (~m).any() and img[m].mean() > img[~m].mean():
        m = ~m
    return m, num_iter

def run_rsf_local_ac(img, init_mask, sigma=6.0, mu=0.20, nu=0.0, dt=0.2, max_iter=120, eps=1.0):
    I = img.astype(np.float64)
    vmin, vmax = I.min(), I.max()
    if vmax > vmin:
        I = (I - vmin) / (vmax - vmin)
    phi = np.where(init_mask, 2.0, -2.0).astype(np.float64)
    ones = np.ones_like(I)
    K_I = ndi.gaussian_filter(I, sigma=sigma, mode="reflect")
    K_1 = ndi.gaussian_filter(ones, sigma=sigma, mode="reflect")

    for it in range(1, max_iter + 1):
        H = 0.5 * (1.0 + (2.0 / np.pi) * np.arctan(phi / eps))
        D = (eps / np.pi) / (eps**2 + phi**2)

        f1 = ndi.gaussian_filter(I * H, sigma=sigma, mode="reflect") / np.maximum(ndi.gaussian_filter(H, sigma=sigma, mode="reflect"), 1e-6)
        f2 = ndi.gaussian_filter(I * (1.0 - H), sigma=sigma, mode="reflect") / np.maximum(ndi.gaussian_filter(1.0 - H, sigma=sigma, mode="reflect"), 1e-6)

        e1 = K_1 * (I ** 2) - 2.0 * I * ndi.gaussian_filter(f1, sigma=sigma, mode="reflect") + ndi.gaussian_filter(f1 ** 2, sigma=sigma, mode="reflect")
        e2 = K_1 * (I ** 2) - 2.0 * I * ndi.gaussian_filter(f2, sigma=sigma, mode="reflect") + ndi.gaussian_filter(f2 ** 2, sigma=sigma, mode="reflect")
        data_term = -D * (e1 - e2)

        gy, gx = np.gradient(phi)
        gnorm = np.sqrt(gx**2 + gy**2 + 1e-10)
        nx, ny = gx / gnorm, gy / gnorm
        _, nxx = np.gradient(nx)
        nyy, _ = np.gradient(ny)
        curv = nxx + nyy
        lap = ndi.laplace(phi)
        dist_reg = lap - curv

        phi = phi + dt * (data_term + mu * D * curv + 0.1 * dist_reg)
        phi = np.clip(phi, -4.0, 4.0)

    m = phi > 0
    if m.any() and (~m).any() and I[m].mean() > I[~m].mean():
        m = ~m
    return m, max_iter

def run_adaptive_otsu_cv(rgb_f, upstream_cv_fn):
    blue = rgb_f[:, :, 2]
    cl = closing(blue, morph_disk(2))
    enh = equalize_adapthist(np.clip(cl, 0.0, 1.0), clip_limit=0.02)
    z = ndi.gaussian_filter(enh, sigma=1.0, mode="reflect")
    m0 = z <= otsu_1d(z.ravel())
    init = (ndi.distance_transform_edt(m0) - ndi.distance_transform_edt(~m0)) / (z.shape[1] / 2.0)
    m, _, e = upstream_cv_fn(z, mu=0.25, lambda1=1, lambda2=1, tol=1e-3, max_num_iter=500, dt=0.5, init_level_set=init, extended_output=True)
    if m.any() and (~m).any() and z[m].mean() > z[~m].mean():
        m = ~m
    return m, len(e)
