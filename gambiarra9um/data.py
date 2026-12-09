"""PHerc0139 ink training data at the native 9.362 um pitch: datasets, sheet readout, loss and metrics.

Targets (data/targets/*.npy, one row per label window, built from the published PHerc0139 ink labels of segments
20260126000000-w045_2026012619 and 20250831000000-w040_2025083102):
  grid    (N, 32, 32, 3) float16  sheet sample positions of the window, page coordinates (x, y, z)
  normal  (N, 32, 32, 3) float16  sheet normals, page coordinates
  affine  (N, 4, 3)      float32  page -> crop transform (row 0 = offset, rows 1-3 = linear part)
  target  (N, 32, 32)    uint8    ink label (0/1) per sheet pixel
  weight  (N, 32, 32)    uint8    1 = labelled pixel
  raw_center (N, 3)      float64  window centre in volume voxels (z, y, x); a crop is the 64^3 cube around rint(centre)
  key     (N, 3)         int32    key[:, 0] = tiling pass (0/1, two half-offset passes over the segment)
  split   (N,)           uint8    0 = train, 1 = val (3D blocks of 128 vx hashed 15% val; train windows within 64 vx of
                                  a val window removed)
Supervision is read out of the predicted 64^3 logit cube along each window's sheet: at every sheet pixel 3 samples along
the normal are pooled with a Gaussian log-sum-exp, and pixels whose samples leave the cube are masked.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

CROP = 64
VX = 1.0 / 32                       # one voxel in normalized crop coordinates ([-1, 1] spans 64 vx)
PAGE_SCALE = torch.tensor((16., 16., 16.))
PAGE_OFFSET = torch.tensor((15.5, 31.5, 31.5))
NORMAL_STEP = 9.6                   # offset between the 3 normal samples, in the stored normal's units
TARGETS = ('grid', 'normal', 'affine', 'target', 'weight', 'raw_center', 'key', 'split')


def load_targets(root):
    root = Path(root)
    return {k: np.load(root / f'{k}.npy', mmap_mode='r') for k in TARGETS}


def volume_shape(zarr_path):
    return tuple(json.loads((Path(zarr_path) / '.zarray').read_text())['shape'])


def to_crop(grid, affine, vector=False):
    """page coordinates (x, y, z) -> normalized crop coordinates (x, y, z), align_corners=False."""
    index = grid.float().flip(-1) * PAGE_SCALE.to(grid.device)
    if not vector:
        index = index + PAGE_OFFSET.to(grid.device)
    flat = index.reshape(len(grid), -1, 3) @ affine[:, 1:].float()
    if not vector:
        flat = flat + affine[:, None, 0].float()
    return (flat * (CROP - 1) / CROP).reshape(grid.shape)


class TrainDataset(Dataset):
    """Random 64^3 native crop around a train window (+- `jitter` vx); supervision = up to `max_windows` pass-0 train
    windows whose centre lies within `reach` vx (L-inf) of the crop centre, nearest first."""

    def __init__(self, targets_dir, zarr_path, jitter=16, max_windows=96, reach=56.0, epoch_len=200000):
        self.t = load_targets(targets_dir)
        self.zarr_path, self.jitter, self.M, self.reach, self.epoch_len = str(zarr_path), int(jitter), max_windows, reach, epoch_len
        D, H, W = volume_shape(zarr_path)
        sp, wt = np.asarray(self.t['split']), np.asarray(self.t['weight'])
        idxs = np.where((sp == 0) & (wt.sum(axis=(1, 2)) > 0))[0]
        c = np.rint(np.asarray(self.t['raw_center'])[idxs]).astype(np.int64)
        pad = CROP // 2 + self.jitter
        ok = (c >= pad).all(1) & (c[:, 0] + pad <= D) & (c[:, 1] + pad <= H) & (c[:, 2] + pad <= W)
        self.idxs, self.centers = idxs[ok], c[ok].astype(np.float32)
        key = np.asarray(self.t['key'])
        self.A = np.flatnonzero(key[self.idxs, 0] == 0)
        self.treeA = cKDTree(self.centers[self.A])
        self._z = None

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, _):
        if self._z is None:
            import zarr
            self._z = zarr.open(self.zarr_path, mode='r')
        k = random.randrange(len(self.idxs))
        J = self.jitter
        j = np.array([random.randint(-J, J) for _ in range(3)], np.float32) if J > 0 else np.zeros(3, np.float32)
        c = self.centers[k] + j
        cz, cy, cx = (int(v) for v in c)
        h = CROP // 2
        crop = np.asarray(self._z[cz - h:cz + h, cy - h:cy + h, cx - h:cx + h], dtype=np.float32)
        if not crop.any():
            raise RuntimeError(f'all-zero CT crop at {(cz, cy, cx)}: CT chunks missing? run download.py')
        nb = self.A[self.treeA.query_ball_point(c, r=self.reach, p=np.inf)]
        nb = nb[np.argsort(np.abs(self.centers[nb] - c).max(1))[:self.M]]
        M = self.M
        out = dict(grid=np.zeros((M, 32, 32, 3), np.float32), normal=np.zeros((M, 32, 32, 3), np.float32),
                   affine=np.zeros((M, 4, 3), np.float32), target=np.zeros((M, 32, 32), np.float32),
                   weight=np.zeros((M, 32, 32), np.float32), shift_xyz=np.zeros((M, 3), np.float32))
        n = len(nb)
        if n:
            rows = self.idxs[nb]
            for name in ('grid', 'normal', 'affine', 'target', 'weight'):
                out[name][:n] = self.t[name][rows]
            out['shift_xyz'][:n] = (self.centers[nb] - c)[:, ::-1] * VX
        return dict(ct=crop, **out)


class ValDataset(Dataset):
    """one 64^3 crop per val window, centred on rint(raw_center); single-window supervision."""

    def __init__(self, targets_dir, zarr_path):
        self.t = load_targets(targets_dir)
        self.zarr_path = str(zarr_path)
        D, H, W = volume_shape(zarr_path)
        idxs = np.where(np.asarray(self.t['split']) == 1)[0]
        c = np.rint(np.asarray(self.t['raw_center'])[idxs]).astype(np.int64)
        h = CROP // 2
        ok = (c >= h).all(1) & (c[:, 0] + h <= D) & (c[:, 1] + h <= H) & (c[:, 2] + h <= W)
        self.idxs = idxs[ok]
        self._z = None

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        if self._z is None:
            import zarr
            self._z = zarr.open(self.zarr_path, mode='r')
        i = int(self.idxs[k])
        cz, cy, cx = [int(round(v)) for v in self.t['raw_center'][i]]
        h = CROP // 2
        crop = np.asarray(self._z[cz - h:cz + h, cy - h:cy + h, cx - h:cx + h], dtype=np.float32)
        return dict(ct=crop, grid=np.asarray(self.t['grid'][i], np.float32), normal=np.asarray(self.t['normal'][i], np.float32),
                    affine=np.asarray(self.t['affine'][i], np.float32), target=np.asarray(self.t['target'][i], np.float32),
                    weight=np.asarray(self.t['weight'][i], np.float32))


def normalize01(ct):
    """per-crop 1st/99th percentile -> [0, 1] (the gambiarra input convention). ct (B, 1, D, H, W)."""
    B = ct.shape[0]
    q = torch.quantile(ct.reshape(B, -1).float(), torch.tensor([0.01, 0.99], device=ct.device), dim=1)
    lo, hi = q[0].view(B, 1, 1, 1, 1), q[1].view(B, 1, 1, 1, 1)
    return ((ct - lo) / (hi - lo + 1e-6)).clamp(0, 1)


def sample_volume(volume, grid):
    """bilinear sample of (B, C, D, H, W) at (B, H', W', 3) normalized xyz; valid = inside the voxel-centre extent."""
    lim = grid.new_tensor([1 - 1 / volume.shape[-1], 1 - 1 / volume.shape[-2], 1 - 1 / volume.shape[-3]])
    valid = torch.isfinite(grid).all(-1) & (grid.abs() <= lim + 1e-6).all(-1)
    safe = torch.where(valid[..., None], grid, torch.zeros_like(grid))
    out = F.grid_sample(volume.float(), safe[:, None].float(), mode='bilinear', padding_mode='zeros', align_corners=False)
    return out.squeeze(2), valid[:, None]


def band_readout(vol, s_grid, s_norm, weight, samples=3):
    """vol (B,1,D,H,W); s_grid / s_norm (B,M,32,32,3) crop coords; weight (B,M,32,32)
    -> logits (B*M,1,32,32): Gaussian log-sum-exp over `samples` offsets along the normal; weight * all-samples-inside."""
    B, M, Hh, Ww, _ = s_grid.shape
    idx = torch.arange(-(samples // 2), samples // 2 + 1, device=vol.device, dtype=torch.float32)
    q = s_grid[:, :, None] + (idx * NORMAL_STEP)[None, None, :, None, None, None] * s_norm[:, :, None]
    S = q.shape[2]
    vals, valid = sample_volume(vol.float(), q.reshape(B, M * S * Hh, Ww, 3))
    vals = vals.reshape(B, M, S, Hh, Ww)
    ok = valid.reshape(B, M, S, Hh, Ww).all(2) & torch.isfinite(s_norm).all(-1) & (s_norm.square().sum(-1) > 0)
    lp = -0.5 * (idx / 2.0) ** 2
    lp = lp - torch.logsumexp(lp, 0)
    pooled = torch.logsumexp(vals + lp[None, None, :, None, None], dim=2)
    w = weight.reshape(B, M, Hh, Ww) * ok.to(weight.dtype)
    return pooled.reshape(B * M, 1, Hh, Ww), w.reshape(B * M, 1, Hh, Ww)


def train_readout(vol, b, samples=3):
    """multi-window readout for a TrainDataset batch (on the vol's device)."""
    dev = vol.device
    B, M = b['grid'].shape[:2]
    aff = b['affine'].to(dev).reshape(B * M, 4, 3)
    g = to_crop(b['grid'].to(dev).reshape(B * M, 32, 32, 3), aff) + b['shift_xyz'].to(dev).reshape(B * M, 1, 1, 3)
    n = to_crop(b['normal'].to(dev).reshape(B * M, 32, 32, 3), aff, vector=True)
    logits, w = band_readout(vol, g.reshape(B, M, 32, 32, 3), n.reshape(B, M, 32, 32, 3), b['weight'].to(dev), samples)
    return logits, b['target'].to(dev).reshape(B * M, 1, 32, 32), w


def val_readout(vol, b, samples=3):
    dev = vol.device
    aff = b['affine'].to(dev).float()
    g = to_crop(b['grid'].to(dev).float(), aff)
    n = to_crop(b['normal'].to(dev).float(), aff, vector=True)
    logits, w = band_readout(vol, g[:, None], n[:, None], b['weight'].to(dev).float()[:, None], samples)
    return logits, b['target'].to(dev)[:, None], w


def ink_loss(logits, target, weight):
    """weighted BCE + (1 - Tversky(alpha .65 on FP, beta .35 on FN)), precision-leaning (F0.5-style)."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    bce = (bce * weight).sum() / weight.sum().clamp(min=1.0)
    p = torch.sigmoid(logits)
    tp = (p * target * weight).sum()
    fp = (p * (1.0 - target) * weight).sum()
    fn = ((1.0 - p) * target * weight).sum()
    return bce + 1.0 - (tp + 1.0) / (tp + 0.65 * fp + 0.35 * fn + 1.0)


def ink_metrics(logits, targets, weights):
    """pixel ROC-AUC, average precision and F0.5 (at p > .5) over labelled pixels (1-D numpy arrays)."""
    valid = weights > 0
    y = (targets[valid] > 0.5).astype(np.int32)
    p = 1.0 / (1.0 + np.exp(-np.clip(logits[valid], -30, 30)))
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5, 0.0, 0.0
    ys = y[np.argsort(-p)]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    trapz = getattr(np, 'trapezoid', None) or np.trapz
    auc = float(trapz(tp / tp[-1], fp / fp[-1]))
    ap = float(((tp / np.maximum(tp + fp, 1)) * ys).sum() / tp[-1])
    pr = p > 0.5
    tp5, fp5, fn5 = float((pr & (y == 1)).sum()), float((pr & (y == 0)).sum()), float((~pr & (y == 1)).sum())
    return auc, ap, (1.25 * tp5) / max(1.25 * tp5 + 0.25 * fn5 + fp5, 1e-6)
