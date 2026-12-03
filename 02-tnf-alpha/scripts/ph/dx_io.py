"""Minimal OpenDX (APBS) grid reader and trilinear interpolation."""
import os
import gzip
import numpy as np


def read_dx(path):
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        with gzip.open(path + ".gz", "rt") as fh:
            lines = fh.readlines()
    else:
        with open(path) as fh:
            lines = fh.readlines()
    nx = ny = nz = None
    origin = None
    delta = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("object 1 class gridpositions counts"):
            nx, ny, nz = (int(x) for x in ln.split()[-3:])
        elif ln.startswith("origin"):
            origin = np.array([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("delta"):
            delta.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("object 3 class array"):
            i += 1
            break
        i += 1
    data = []
    n = nx * ny * nz
    while len(data) < n and i < len(lines):
        ln = lines[i]
        if ln.startswith("attribute") or ln.startswith("object") or ln.startswith("component"):
            break
        data.extend(float(x) for x in ln.split())
        i += 1
    arr = np.array(data[:n]).reshape(nx, ny, nz)
    d = np.array([delta[0][0], delta[1][1], delta[2][2]])
    return dict(origin=origin, delta=d, shape=(nx, ny, nz), data=arr)


def interp(grid, pts):
    """Trilinear interpolation of grid['data'] at pts (N,3); NaN outside the grid."""
    pts = np.asarray(pts, float)
    f = (pts - grid["origin"]) / grid["delta"]
    nx, ny, nz = grid["shape"]
    i0 = np.floor(f).astype(int)
    out = np.full(len(pts), np.nan)
    ok = (i0[:, 0] >= 0) & (i0[:, 1] >= 0) & (i0[:, 2] >= 0) & (i0[:, 0] < nx - 1) & (i0[:, 1] < ny - 1) & (i0[:, 2] < nz - 1)
    f0 = f[ok] - i0[ok]
    ii = i0[ok]
    d = grid["data"]
    c = np.zeros(ok.sum())
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f0[:, 0] if dx else 1 - f0[:, 0]) * (f0[:, 1] if dy else 1 - f0[:, 1]) * (f0[:, 2] if dz else 1 - f0[:, 2])
                c += w * d[ii[:, 0] + dx, ii[:, 1] + dy, ii[:, 2] + dz]
    out[ok] = c
    return out
