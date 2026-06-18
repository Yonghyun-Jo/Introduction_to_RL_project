#!/usr/bin/env python3
"""Future contact-force prediction — time-series validation figure.

"추정이 정확하다"를 독자에게 직관적으로 보이는 그림.
  (a) Current: GT Fz vs now-estimate (현재 추정이 실측을 따라감)
  (b) Far future: t-8(약 160 ms 전)에 만든 far 예측 vs 현재 실측 GT
      → 미리 만든 예측이 실제로 일어난 힘과 겹침 = 미래 예측이 정확함

Usage:
  conda run -n p73 python scripts/saliency/plot_force_timeseries.py \
    --obs data/saliency_analysis/no_push/obs.npz --checkpoint <model.pt>
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FORCE_SCALE = 600.0
NEAR_C, FAR_C = 3, 8   # near center +3 step(60ms), far center +8 step(160ms)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--obs", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--win", type=int, default=160, help="window length in steps (50Hz)")
    return p.parse_args()


def build_net(sd, prefix, device):
    wk = sorted([k for k in sd if k.startswith(prefix) and ".weight" in k and "normalizer" not in k])
    L = []
    for k in wk:
        w = sd[k]; L.append(nn.Linear(w.shape[1], w.shape[0]))
        if k != wk[-1]: L.append(nn.ELU())
    net = nn.Sequential(*L).to(device)
    net.load_state_dict({k.replace(prefix, ""): v for k, v in sd.items()
                         if k.startswith(prefix) and "normalizer" not in k})
    net.eval(); return net


def main():
    a = parse_args()
    base = Path(__file__).resolve().parent.parent.parent
    fig_dir = base / "figures"; fig_dir.mkdir(exist_ok=True)

    d = np.load(a.obs, allow_pickle=True)
    obs = d["obs"].astype(np.float32)       # (T,N,470)
    foot_fz = d["foot_fz"].astype(np.float32)  # (T,N,2) [L,R] in N
    done = d["done"].astype(bool) if "done" in d else np.zeros(obs.shape[:2], bool)
    dt = float(d["dt"]); T, N, D = obs.shape

    sd = torch.load(a.checkpoint, map_location=a.device, weights_only=False)
    sd = sd.get("model_state_dict", sd.get("state_dict", sd))
    enc = build_net(sd, "encoder.", a.device)
    osc = sd.get("policy_obs_scale", torch.ones(D)).to(a.device)

    # estimate z3:9 for all envs
    est = np.zeros((T, N, 6), np.float32)
    with torch.no_grad():
        for n in range(N):
            est[:, n] = enc(torch.tensor(obs[:, n], device=a.device) * osc)[:, 3:9].cpu().numpy()
    est *= FORCE_SCALE  # dims: [L_now,R_now,L_near,R_near,L_far,R_far]

    # auto foot mapping (dim0 -> L or R) via now-corr
    e0 = est[:, :, 0].ravel(); gL = foot_fz[:, :, 0].ravel(); gR = foot_fz[:, :, 1].ravel()
    dim0_is_L = np.corrcoef(e0, gL)[0, 1] >= np.corrcoef(e0, gR)[0, 1]
    gt_col0 = 0 if dim0_is_L else 1   # GT col for est dims {0,2,4}

    # pick a clean window (no resets) on env with highest force variance
    best = None
    for n in range(N):
        for s in range(0, T - a.win, a.win // 2):
            if done[s:s + a.win + FAR_C, n].any():
                continue
            v = foot_fz[s:s + a.win, n, gt_col0].std()
            if best is None or v > best[0]:
                best = (v, n, s)
    _, n, s = best
    sl = slice(s, s + a.win)
    t = np.arange(a.win) * dt

    gt = foot_fz[sl, n, gt_col0]
    now_e = est[sl, n, 0]
    far_e_at_pred = est[s - FAR_C: s - FAR_C + a.win, n, 4]  # far est made FAR_C steps earlier

    plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "axes.titlesize": 14,
                         "legend.fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 6.2), sharex=True,
                                   gridspec_kw={"hspace": 0.18})

    # (a) current
    ax1.fill_between(t, 0, gt, color="#BDBDBD", alpha=0.6, label="Ground truth $F_z$", zorder=1)
    ax1.plot(t, now_e, color="#1565C0", lw=2.0, label="Estimated (now)", zorder=3)
    ax1.set_ylabel("$F_z$ [N]")
    ax1.set_title("(a) Current contact force estimation")
    ax1.legend(loc="upper right"); ax1.grid(alpha=0.15)
    ycap = max(np.percentile(gt, 98), now_e.max(), far_e_at_pred.max()) * 1.2
    ax1.set_ylim(0, ycap)

    # (b) far future prediction, aligned at target time
    ax2.fill_between(t, 0, gt, color="#BDBDBD", alpha=0.6, label="Ground truth $F_z$", zorder=1)
    ax2.plot(t, far_e_at_pred, color="#E65100", lw=2.0, ls="--",
             label=f"Predicted {FAR_C*dt*1000:.0f} ms earlier", zorder=3)
    ax2.set_ylabel("$F_z$ [N]"); ax2.set_xlabel("Time [s]")
    ax2.set_title(f"(b) Far-future prediction ($t{{-}}{FAR_C*dt*1000:.0f}$ ms) vs.\\ actual")
    ax2.legend(loc="upper right"); ax2.grid(alpha=0.15)
    ax2.set_ylim(0, ycap)

    fig.tight_layout()
    path = fig_dir / "force_prediction_timeseries.png"
    fig.savefig(path); plt.close(fig)
    print(f"[fig] {path}  (env={n}, step={s}, foot={'L' if dim0_is_L else 'R'})")


if __name__ == "__main__":
    main()
