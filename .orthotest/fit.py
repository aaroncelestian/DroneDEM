import numpy as np, cv2
from scipy import ndimage
o = np.load('.orthotest/obs.npz')
idx, pid, val, uv, dirv, mos, mask = [o[k] for k in ('idx','pid','val','uv','dirv','mos','mask')]
H, W = mask.shape
N = pid.max()+1
G = 16
ui = np.clip((uv[:,0]*G).astype(int),0,G-1); vi = np.clip((uv[:,1]*G).astype(int),0,G-1)
ub = vi*G+ui
D = 0.9
di = np.clip(((dirv[:,0]+D)/(2*D)*G).astype(int),0,G-1); dj = np.clip(((dirv[:,1]+D)/(2*D)*G).astype(int),0,G-1)
db = dj*G+di
print(np.percentile(np.abs(dirv),99))

def mean(keys, v, n, w=None):
    if w is None: w = np.ones(len(keys), np.float32)
    cnt = np.bincount(keys, w, n)
    out = np.stack([np.bincount(keys, v[:,k]*w, n) for k in range(3)], 1)
    return (out/np.maximum(cnt,1e-6)[:,None]).astype(np.float32), cnt

gain = np.zeros((N,3),np.float32); vig = np.zeros((G*G,3),np.float32); sun = np.zeros((G*G,3),np.float32)
cnt = np.bincount(idx, minlength=H*W)
multi = cnt[idx] >= 2
for it in range(12):
    corr = val - gain[pid] - vig[ub] - sun[db]
    g, _ = mean(idx, corr, H*W)
    res = val - g[idx]
    w = np.where(multi, 1/(1+(np.abs(res - gain[pid] - vig[ub] - sun[db]).mean(1)/0.1)**2), 0).astype(np.float32)
    gain, _ = mean(pid, res - vig[ub] - sun[db], N, w)
    gain -= np.median(gain, 0)
    vv, c = mean(ub, res - gain[pid] - sun[db], G*G, w)
    vig = ndimage.gaussian_filter(vv.reshape(G,G,3), (1,1,0)).reshape(-1,3); vig -= vig.mean(0)
    ss, c = mean(db, res - gain[pid] - vig[ub], G*G, w)
    ss[c<1000]=0
    sun = ndimage.gaussian_filter(ss.reshape(G,G,3), (1,1,0)).reshape(-1,3); sun -= sun[c>=1000].mean(0)
    corr = val - gain[pid] - vig[ub] - sun[db]
    print(it, np.median(np.abs(corr-g[idx])[multi]), np.std(gain,0), np.ptp(vig,0), np.ptp(sun,0))

corr = val - gain[pid] - vig[ub] - sun[db]
dist = np.hypot(dirv[:,0], dirv[:,1])
w = np.exp(-(dist/0.35)**2).astype(np.float32)+1e-3
g, c = mean(idx, corr, H*W, w)
g = g.reshape(H,W,3); have = (cnt.reshape(H,W)>0)
lm = np.log(np.maximum(mos,2))
def nblur(a, m, s):
    m = m.astype(np.float32)
    return cv2.GaussianBlur(a*m[...,None],(0,0),s)/np.maximum(cv2.GaussianBlur(m,(0,0),s),1e-4)[...,None]
both = mask & have
for s in (3, 6, 10):
    diff = nblur(g-lm, both, s)
    out = np.exp(lm + diff)
    out[~mask]=0
    cv2.imwrite(f'.orthotest/fit{s}.jpg', cv2.resize(np.clip(out,0,255).astype(np.uint8)[...,::-1], (1100, int(1100*H/W)), interpolation=cv2.INTER_AREA))
cons = np.exp(g); cons[~have]=0
cv2.imwrite('.orthotest/cons.jpg', cv2.resize(np.clip(cons,0,255).astype(np.uint8)[...,::-1], (1100, int(1100*H/W)), interpolation=cv2.INTER_AREA))
np.save('.orthotest/g.npy', g)
