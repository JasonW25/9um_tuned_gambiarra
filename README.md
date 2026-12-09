# gambiarra at 9 µm: native-resolution ink detection for PHerc0139

Fine-tunes the [gambiarra ink model](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra)
(a ~24.5M-parameter residual 3D U-Net trained on PHercParis4 at 4.8 µm) directly on the **native 9.362 µm** scan of
PHerc0139, using the published ink labels of two segments.

## Quick start

```bash
pip install -r requirements.txt      # plus a CUDA build of PyTorch
python download.py                   # gambiarra weights (Hugging Face) + ~2.4 GB of CT chunks (Vesuvius open data)
python train.py                      # 2000 steps, batch 8, ~6.6 GB GPU memory
```

`train.py` writes `runs/gambiarra9um/{last.pt, history.json, val_preds_s*.npz}` and prints the pixel ROC-AUC, average
precision and F0.5 on the held-out windows at steps 1000 and 2000. To score a checkpoint:
`python train.py --eval_only runs/gambiarra9um/last.pt`.

The weights are not stored in this folder. `download.py` fetches them from Hugging Face and checks the sha256, and
`train.py` fetches them on first use if they are missing.

## Reference results

Held-out set: 1370 label windows (32×32 sheet pixels each), pixel ROC-AUC on labelled pixels.

| run | step 1000 | step 2000 |
|---|---|---|
| pretrained gambiarra, this recipe (seed 42) | .684 | **.694** |
| same architecture, random init (lr 1e-3, warmup 200, cosine to 0) | .54 | .58 |

Run-to-run spread between data seeds is about ±.01. Most of the result comes from the Paris4 pretraining: 2000 steps
from scratch barely learns on these labels.

## How the model is adapted to 9 µm

The released network pools its 4.8 µm input 2× at encoder stage 1, so from stage 1 on it already works at ~9.6 µm.
`gambiarra9um/model.py` builds `Gambiarra9um`:

- the released checkpoint is loaded strictly into the original architecture;
- stage 1 keeps its weights but drops its stride (and the average-pool in its skip path), so stages 1–4 and decoder
  stages 0–2 see features at the physical scale they were trained at;
- stage 0 becomes a full-resolution stem on the native input and adapts during fine-tuning;
- the decoder stops at native resolution: the last 2× up-convolution and its decoder stage are removed, and a new
  1×1×1 head (64 → 1) reads the ink logit.

Input: a 64³ native crop, normalized per crop by its 1st/99th percentiles to [0, 1]. Output: 64³ ink logits.

## Data

**CT.** `PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr`, level 0, from the public
[Vesuvius Challenge open-data bucket](https://vesuvius-challenge-open-data.s3.amazonaws.com/). `download.py` fetches
only the 128³ chunks that the label windows touch (1149 chunks) into a sparse local zarr, `data/ct/PHerc0139_9.362um.zarr`.

**Targets** (`data/targets/`, shipped with this folder, 79 MB). They are built from the published PHerc0139 ink labels of
segments `20260126000000-w045_2026012619` and `20250831000000-w040_2025083102` and their meshes. The segment surface is
tiled into 32×32-pixel windows in two half-offset passes. Each window stores:

| file | shape | content |
|---|---|---|
| `grid.npy` | (N, 32, 32, 3) | sheet sample positions, page coordinates (x, y, z) |
| `normal.npy` | (N, 32, 32, 3) | sheet normals, page coordinates |
| `affine.npy` | (N, 4, 3) | page → crop transform (row 0 offset, rows 1–3 linear) |
| `target.npy` | (N, 32, 32) | ink label 0/1 per sheet pixel |
| `weight.npy` | (N, 32, 32) | 1 = labelled pixel |
| `raw_center.npy` | (N, 3) | window centre in volume voxels (z, y, x) |
| `key.npy` | (N, 3) | `key[:, 0]` = tiling pass (0/1) |
| `split.npy` | (N,) | 0 = train (4319), 1 = val (1370) |

Split: the volume is cut into 3D blocks of 128 voxels, and 15% of blocks (hashed) are validation. Train windows within
64 voxels of any validation window are dropped, so train and val crops don't overlap.

**Training samples.** A training sample is a 64³ crop around a random train window, shifted by up to ±16 voxels. Every
pass-0 train window whose centre is within 56 voxels of the crop centre supervises it (up to 96 windows). The predicted
logit cube is read out along each window's sheet: 3 samples along the normal at each sheet pixel are pooled with a
Gaussian log-sum-exp, and pixels whose samples leave the cube are masked. The loss is weighted BCE + (1 − Tversky), with
α = .65 on false positives and β = .35 on false negatives, which leans toward precision.

## Files

```
download.py               weights + CT chunks
train.py                  fine-tune / evaluate
gambiarra9um/model.py     released architecture + native-resolution adaptation
gambiarra9um/data.py      datasets, sheet readout, loss, metrics
data/targets/             label windows (included)
```

## License and credits

Code: MIT. The gambiarra model is MIT-licensed by its authors: weights on Hugging Face
([scrollprize/ink_paris4_3d_4.8um_gambiarra](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra)), original
training and inference code in [ScrollPrize/villa](https://github.com/ScrollPrize/villa/tree/ink-paris4-3d-gambiarra/vesuvius/src/vesuvius/ink_detection/paris4_3d_gambiarra)
(branch `ink-paris4-3d-gambiarra`). This folder re-implements the network in plain PyTorch with matching parameter names,
so the released checkpoint loads strictly without Villa installed.
The CT and ink labels come from the [Vesuvius Challenge](https://scrollprize.org/) open data; please follow its data
terms and cite it.
