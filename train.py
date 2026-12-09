"""Fine-tune gambiarra on native PHerc0139 (9.362 um) ink labels, and/or evaluate a checkpoint on the held-out windows.

  python train.py                                  # 2000 steps, batch 8, evals at 1000 / 2000  (~25 min on a 16 GB GPU)
  python train.py --eval_only runs/gambiarra9um/last.pt
  python train.py --init random --lr 1e-3 --warmup 200 --lr_floor 0      # from-scratch baseline

Reference (this recipe, seed 42, 1370 val windows): val pixel ROC-AUC ~.68 at step 1000, ~.69 at step 2000.
Peak memory ~6.6 GB at batch 8 (bf16 autocast, torch.compile).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gambiarra9um import data as D  # noqa: E402
from gambiarra9um.model import Gambiarra9um, load_pretrained  # noqa: E402


def cycle(loader):
    while True:
        yield from loader


@torch.no_grad()
def evaluate(model, loader, samples, save=None):
    model.eval()
    L, T, W = [], [], []
    for b in loader:
        x = D.normalize01(b['ct'].cuda()[:, None])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            vol = model(x).float()
        lg, t, w = D.val_readout(vol, b, samples)
        L.append(lg.flatten().cpu()); T.append(t.flatten().cpu()); W.append(w.flatten().cpu())
    L, T, W = (torch.cat(v).float().numpy() for v in (L, T, W))
    if save:
        np.savez_compressed(save, logits=L, target=T, weight=W)
    model.train()
    auc, ap, f05 = D.ink_metrics(L, T, W)
    return dict(auc=round(auc, 4), ap=round(ap, 4), f05=round(f05, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(HERE / 'data'))
    ap.add_argument('--out', default=str(HERE / 'runs' / 'gambiarra9um'))
    ap.add_argument('--init', default='pretrained', choices=['pretrained', 'random'])
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--lr_floor', type=float, default=0.1, help='cosine decays to lr * lr_floor')
    ap.add_argument('--eval_at', default='1000,2000')
    ap.add_argument('--samples', type=int, default=3, help='readout samples along the sheet normal')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no_compile', action='store_true')
    ap.add_argument('--eval_only', default=None, help='checkpoint to evaluate (skips training)')
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    data = Path(a.data)
    targets, ct = data / 'targets', data / 'ct' / 'PHerc0139_9.362um.zarr'
    weights = data / 'weights' / 'model.safetensors'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.init == 'pretrained' and not weights.exists():      # fetched from Hugging Face on first use
        from download import download_weights
        download_weights(weights.parent)
    model = (load_pretrained(weights) if a.init == 'pretrained' else Gambiarra9um()).cuda()
    vdl = DataLoader(D.ValDataset(targets, ct), batch_size=4, shuffle=False, num_workers=2)
    if a.eval_only:
        model.load_state_dict(torch.load(a.eval_only, map_location='cuda')['state_dict'])
        print(json.dumps(evaluate(model, vdl, a.samples, save=out / 'val_preds_eval.npz')))
        return

    ds = D.TrainDataset(targets, ct)
    print(f'{torch.cuda.get_device_name(0)} | train windows {len(ds.idxs)} | val windows {len(vdl.dataset)} | {vars(a)}', flush=True)

    def worker_init(wid):
        s = a.seed + 1000 + wid
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
    it = cycle(DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=True, drop_last=True,
                          persistent_workers=a.workers > 0, worker_init_fn=worker_init,
                          generator=torch.Generator().manual_seed(a.seed)))
    fwd = model if a.no_compile else torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    eval_at = {int(v) for v in a.eval_at.split(',')} | {a.steps}
    hist, t0, run = [], time.time(), []
    model.train()
    for step in range(1, a.steps + 1):
        b = next(it)
        x = D.normalize01(b['ct'].cuda(non_blocking=True)[:, None])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            vol = fwd(x)
        logits, target, w = D.train_readout(vol.float(), b, a.samples)
        loss = D.ink_loss(logits, target, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = a.lr * min(1.0, step / a.warmup) * (a.lr_floor + (1 - a.lr_floor) * 0.5 * (1 + np.cos(np.pi * step / a.steps)))
        for g in opt.param_groups:
            g['lr'] = lr
        opt.step()
        run.append(loss.item())
        if step % 50 == 0:
            print(f'step {step:5d} | loss {np.mean(run):.4f} | lr {lr:.2e} | '
                  f'{torch.cuda.max_memory_allocated() / 2**30:.1f} GB | {time.time() - t0:.0f}s', flush=True)
            run = []
        if step in eval_at:
            r = dict(step=step, **evaluate(model, vdl, a.samples, save=out / f'val_preds_s{step}.npz'),
                     time_s=round(time.time() - t0))
            hist.append(r)
            print(f'[eval {step}] {r}', flush=True)
            (out / 'history.json').write_text(json.dumps(hist, indent=1))
            torch.save(dict(state_dict=model.state_dict(), step=step, args=vars(a)), out / 'last.pt')
    print('done', flush=True)


if __name__ == '__main__':
    main()
