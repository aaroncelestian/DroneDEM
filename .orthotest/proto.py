import json, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, rasterio
from rasterio.enums import Resampling
from scipy import ndimage
sys.path.insert(0, '.')
from surface_products import _nearest_fill

R = Path.home() / 'DroneDEM_runs' / sys.argv[1]
m = json.loads((R / 'cameras.json').read_text())
off = np.array(m['offset'])
cams = m['cameras']
names = sorted(cams)
cell = 1.0
with rasterio.open(R / 'results/orthomosaic.tif') as s:
    b = s.bounds
    W, H = int(round((b.right-b.left)/cell)), int(round((b.top-b.bottom)/cell))
    mos = s.read(out_shape=(3, H, W), resampling=Resampling.average).transpose(1, 2, 0).astype(np.float32)
    mask = s.dataset_mask(out_shape=(H, W), resampling=Resampling.average) > 250
dsm_p = R/'results/dsm_filled.tif'
if not dsm_p.exists(): dsm_p = R/'results/dsm.tif'
with rasterio.open(dsm_p) as s:
    d = s.read(1, out_shape=(H, W), masked=True, resampling=Resampling.average).astype(np.float32).filled(np.nan) - off[2]
d = _nearest_fill(d)
west, north = b.left-off[0], b.top-off[1]

def observe(i):
    n = names[i]; c = cams[n]
    im = cv2.imread(str(R/'undistorted/images'/n), cv2.IMREAD_REDUCED_COLOR_8)[..., ::-1].astype(np.float32)
    im = cv2.GaussianBlur(im, (0, 0), 1.5)
    w, h = c['size']; fx, fy, cx, cy = c['k']
    r = np.array(c['rotation']); ctr = np.array(c['center'])
    alt = ctr[2] - np.median(d)
    rad = 0.5*np.hypot(w, h)/fx*alt*1.2
    c0 = max(0, int((ctr[0]-rad-west)/cell)); c1 = min(W, int((ctr[0]+rad-west)/cell)+1)
    r0 = max(0, int((north-ctr[1]-rad)/cell)); r1 = min(H, int((north-ctr[1]+rad)/cell)+1)
    if c1 <= c0 or r1 <= r0: return None
    rr, cc = np.mgrid[r0:r1, c0:c1]
    x = west + (cc+0.5)*cell - ctr[0]; y = north - (rr+0.5)*cell - ctr[1]; z = d[r0:r1, c0:c1]-ctr[2]
    dep = r[2,0]*x + r[2,1]*y + r[2,2]*z
    u = fx*(r[0,0]*x+r[0,1]*y+r[0,2]*z)/dep + cx
    v = fy*(r[1,0]*x+r[1,1]*y+r[1,2]*z)/dep + cy
    ok = (dep>1)&(u>8)&(v>8)&(u<w-8)&(v<h-8)
    sx, sy = im.shape[1]/w, im.shape[0]/h
    smp = cv2.remap(im, (u*sx-0.5).astype(np.float32), (v*sy-0.5).astype(np.float32), cv2.INTER_LINEAR)
    idx = (rr[ok]*W + cc[ok]).astype(np.int32)
    return (idx, np.full(len(idx), i, np.int32), np.log(np.maximum(smp[ok], 2)),
            np.stack([u[ok]/w, v[ok]/h], 1).astype(np.float32),
            np.stack([x[ok]/-z[ok], y[ok]/-z[ok]], 1).astype(np.float32))

t = time.time()
with ThreadPoolExecutor(12) as p:
    obs = [o for o in p.map(observe, range(len(names))) if o is not None]
idx, pid, val, uv, dirv = [np.concatenate(a) for a in zip(*obs)]
print(len(idx), time.time()-t)
np.savez('.orthotest/obs.npz', idx=idx, pid=pid, val=val, uv=uv, dirv=dirv, mos=mos, mask=mask)
