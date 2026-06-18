#!/usr/bin/env python3
"""Contact-force estimation accuracy: estimated now/near/far Fz vs ground-truth.

obs.npz(collect_obs.py 신버전, foot_fz/done 포함)를 읽어서:
  - encoder로 latent z_3:9 추정 (= [now,near,far] x 2발, all Fz)
  - ground-truth Fz 시계열에서 near(t+1..t+5)/far(t+6..t+10) GT를 shift로 유도
  - horizon별 RMSE[N]/MAE[N]/R^2 표(tables/) + scatter 그림(figures/)

L/R 매핑은 가정하지 않고 데이터(상관)로 자동 판정.
reset(done) 경계를 넘는 미래 윈도우는 제외.

Usage:
  conda run -n p73 python scripts/saliency/compute_force_accuracy.py \
    --obs data/saliency_analysis/no_push/obs.npz \
    --checkpoint <model.pt>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LATENT_DIM = 64
FORCE_SCALE = 600.0  # est_raw(normalized Fz) * 600 ≈ Fz[N]; Fz scale 1/600 (env cfg + 실측 평균 검증)
# near = t+1..t+5 (20-100 ms), far = t+6..t+10 (100-200 ms) at dt=0.02
NEAR_LO, NEAR_HI = 1, 6
FAR_LO, FAR_HI = 6, 11


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--obs", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def build_net(sd, prefix, device):
    wkeys = sorted([k for k in sd if k.startswith(prefix) and ".weight" in k and "normalizer" not in k])
    layers = []
    for k in wkeys:
        w = sd[k]
        layers.append(nn.Linear(w.shape[1], w.shape[0]))
        if k != wkeys[-1]:
            layers.append(nn.ELU())
    net = nn.Sequential(*layers).to(device)
    net.load_state_dict({k.replace(prefix, ""): v for k, v in sd.items()
                         if k.startswith(prefix) and "normalizer" not in k})
    net.eval()
    return net


def metrics(est, gt):
    """est, gt: 1D arrays in Newtons."""
    err = est - gt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    r = float(np.corrcoef(est, gt)[0, 1])
    return {"rmse_N": rmse, "mae_N": mae, "r2": r2, "pearson": r, "n": int(len(gt))}


def main():
    args = parse_args()
    base = Path(__file__).resolve().parent.parent.parent
    fig_dir = base / "figures"
    tab_dir = base / "tables"
    fig_dir.mkdir(exist_ok=True)
    tab_dir.mkdir(exist_ok=True)

    data = np.load(args.obs, allow_pickle=True)
    if "foot_fz" not in data:
        raise SystemExit(
            "[error] foot_fz 가 obs.npz 에 없습니다. collect_obs.py(신버전)로 재수집 필요:\n"
            "  cd /home/piene/isaaclab5.2/isaaclab_walker\n"
            "  python <repo>/scripts/saliency/collect_obs.py --task Walker-Flat-Play \\\n"
            "    --num_envs 64 --headless --push_force 0 --checkpoint <model.pt> --out <obs.npz>"
        )
    obs = data["obs"].astype(np.float32)          # (T, N, 470)
    foot_fz = data["foot_fz"].astype(np.float32)  # (T, N, 2) = [L, R] in N
    done = data["done"].astype(bool) if "done" in data else np.zeros(obs.shape[:2], bool)
    T, N, D = obs.shape
    print(f"  obs {obs.shape}, foot_fz {foot_fz.shape}, dt={float(data['dt'])}")

    sd = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    sd = sd.get("model_state_dict", sd.get("state_dict", sd))
    encoder = build_net(sd, "encoder.", args.device)
    obs_scale = sd.get("policy_obs_scale", torch.ones(D)).to(args.device)

    # ── estimate z_3:9 for all (t, n) ──
    est_raw = np.zeros((T, N, 6), np.float32)
    with torch.no_grad():
        for n in range(N):
            ot = torch.tensor(obs[:, n, :], device=args.device) * obs_scale
            z = encoder(ot)[:, 3:9].cpu().numpy()
            est_raw[:, n, :] = z
    est_N = est_raw * FORCE_SCALE  # 6 dims: [a_now, b_now, a_near, b_near, a_far, b_far]

    # ── auto-resolve foot mapping: which of est dim0/dim1 (now) is L vs R ──
    # correlate est now (dims 0,1) with GT L,R (now)
    e0 = est_N[:, :, 0].ravel(); e1 = est_N[:, :, 1].ravel()
    gL = foot_fz[:, :, 0].ravel(); gR = foot_fz[:, :, 1].ravel()
    c0L = np.corrcoef(e0, gL)[0, 1]; c0R = np.corrcoef(e0, gR)[0, 1]
    # if est dim0 correlates more with L -> dim0=L(idx0), else dim0=R(idx1)
    dim0_is_L = c0L >= c0R
    foot_of_dim0 = 0 if dim0_is_L else 1   # GT column index for est dims {0,2,4}
    foot_of_dim1 = 1 if dim0_is_L else 0   # GT column index for est dims {1,3,5}
    print(f"  foot mapping: est_dim0 corr L={c0L:.3f} R={c0R:.3f} -> dim0 is "
          f"{'LEFT' if dim0_is_L else 'RIGHT'}")

    # ── build paired (est, gt) per horizon, masking windows crossing resets ──
    horizons = {
        "now":  {"est_dims": (0, 1), "lo": 0, "hi": 1},
        "near": {"est_dims": (2, 3), "lo": NEAR_LO, "hi": NEAR_HI},
        "far":  {"est_dims": (4, 5), "lo": FAR_LO,  "hi": FAR_HI},
    }
    results = {}
    paired = {}  # for plotting
    for hname, h in horizons.items():
        est_list, gt_list = [], []
        for (est_dim, gt_col) in [(h["est_dims"][0], foot_of_dim0), (h["est_dims"][1], foot_of_dim1)]:
            for n in range(N):
                fz = foot_fz[:, n, gt_col]          # (T,)
                dn = done[:, n]
                e = est_N[:, n, est_dim]
                for t in range(T - h["hi"]):
                    # future window must not cross a reset
                    if h["hi"] > 1 and dn[t:t + h["hi"]].any():
                        continue
                    if h["lo"] == 0:
                        gt = fz[t]
                    else:
                        gt = fz[t + h["lo"]: t + h["hi"]].mean()
                    est_list.append(e[t]); gt_list.append(gt)
        est_arr = np.array(est_list); gt_arr = np.array(gt_list)
        results[hname] = metrics(est_arr, gt_arr)
        paired[hname] = (est_arr, gt_arr)
        m = results[hname]
        print(f"  {hname:5s}: RMSE={m['rmse_N']:6.1f}N  MAE={m['mae_N']:6.1f}N  "
              f"R2={m['r2']:.3f}  r={m['pearson']:.3f}  (n={m['n']})")

    # ── LaTeX table ──
    label = {"now": "Current", "near": "Near", "far": "Far"}
    lines = [
        r"% Auto-generated by scripts/saliency/compute_force_accuracy.py — DO NOT EDIT",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Horizon & RMSE [N] & MAE [N] & $R^2$ \\",
        r"\midrule",
    ]
    for h in ["now", "near", "far"]:
        m = results[h]
        lines.append(f"{label[h]} & {m['rmse_N']:.1f} & {m['mae_N']:.1f} "
                     f"& {m['r2']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tab_path = tab_dir / "tab_force_estimation_accuracy.tex"
    tab_path.write_text("\n".join(lines) + "\n")
    print(f"  [tab] {tab_path}")

    # ── scatter figure (3 panels: now/near/far), density via hist2d ──
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14,
                         "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    titles = {"now": "(a) Current $F_z$", "near": "(b) Near future (20–100 ms)",
              "far": "(c) Far future (100–200 ms)"}
    vmax = max(np.percentile(paired[h][1], 99.5) for h in horizons)
    vmax = float(np.ceil(vmax / 100) * 100)
    for ax, h in zip(axes, ["now", "near", "far"]):
        est_arr, gt_arr = paired[h]
        # subsample for plotting speed
        if len(est_arr) > 60000:
            idx = np.random.default_rng(0).choice(len(est_arr), 60000, replace=False)
            est_arr, gt_arr = est_arr[idx], gt_arr[idx]
        ax.hist2d(gt_arr, est_arr, bins=80, range=[[0, vmax], [0, vmax]],
                  cmap="viridis", cmin=1)
        ax.plot([0, vmax], [0, vmax], "r--", lw=1.5, label="$y=x$")
        m = results[h]
        ax.set_title(f"{titles[h]}\n$R^2$={m['r2']:.3f}, RMSE={m['rmse_N']:.0f} N", fontsize=12)
        ax.set_xlabel("Ground-truth $F_z$ [N]")
        if h == "now":
            ax.set_ylabel("Estimated $F_z$ [N]")
        ax.set_xlim(0, vmax); ax.set_ylim(0, vmax)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fpath = fig_dir / "force_estimation_accuracy.png"
    fig.savefig(fpath)
    plt.close(fig)
    print(f"  [fig] {fpath}")

    # ── save summary json ──
    summary = {"force_scale_N": FORCE_SCALE, "foot_mapping_dim0": "L" if dim0_is_L else "R",
               "horizons": results, "_meta": {"obs": args.obs, "checkpoint": args.checkpoint}}
    (Path(args.obs).parent / "force_accuracy_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  [json] {Path(args.obs).parent / 'force_accuracy_summary.json'}")


if __name__ == "__main__":
    main()
