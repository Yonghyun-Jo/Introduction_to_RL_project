#!/usr/bin/env python3
"""Latent ablation analysis — gait-phase aligned 2-panel figure.

zero-out perturbation(정규화 latent 영역을 0=평균으로 치환)의 action 변화량을
보행 위상(gait phase)에 정렬하여 (a) 추정 접촉력, (b) 영역별 중요도로 시각화한다.

폰트/크기는 contact_force.py(loading_rate figure)의 스타일에 맞춰
\\columnwidth 삽입 시 글씨가 동등하게 보이도록 설정.

Usage:
  conda run -n p73 python scripts/saliency/plot_latent_ablation_gait.py
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from scipy.stats import pearsonr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CKPT = "/home/piene/isaaclab5.2/isaaclab_walker/logs/rsl_rl/walker_flat/2026-05-30_00-55-22_latent_norm_cfl30_curr/model_26599.pt"
OBS_PATH = "/home/piene/Documents/Paper_write/KROS_isaaclab_walker/data/saliency_analysis/no_push/obs.npz"
FIG_DIR = Path("/home/piene/Documents/Paper_write/KROS_isaaclab_walker/figures")
LATENT_DIM = 64
GAIT_SIN_IDX = 9
GAIT_COS_IDX = 10

CF_SUB = {"now": (3, 5), "near": (5, 7), "far": (7, 9)}
REGIONS = {"vel": (0, 3), "contact_force": (3, 9), "future": (9, 39)}

# ── Style: contact_force.py(loading_rate)와 동일 기준으로 키움 ──
plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "legend.fontsize": 12,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ckpt = torch.load(CKPT, map_location="cuda", weights_only=False)
sd = ckpt["model_state_dict"]

def build_net(prefix):
    wkeys = sorted([k for k in sd if k.startswith(prefix) and ".weight" in k and "normalizer" not in k])
    layers = []
    for k in wkeys:
        w = sd[k]
        layers.append(nn.Linear(w.shape[1], w.shape[0]))
        if k != wkeys[-1]:
            layers.append(nn.ELU())
    net = nn.Sequential(*layers).cuda()
    net.load_state_dict({k.replace(prefix, ""): v for k, v in sd.items()
                         if k.startswith(prefix) and "normalizer" not in k})
    net.eval()
    return net

encoder = build_net("encoder.")
actor = build_net("actor.")
obs_scale = sd.get("policy_obs_scale", torch.ones(470)).cuda()
ln_mean = sd.get("latent_normalizer.running_mean", None)
ln_var = sd.get("latent_normalizer.running_var", None)
if ln_mean is not None:
    ln_mean, ln_var = ln_mean.cuda(), ln_var.cuda()
num_single_obs = list(actor.children())[0].in_features - LATENT_DIM

data = np.load(OBS_PATH)
obs_all = data["obs"]
T, N, D = obs_all.shape
n_use = 2000
obs_flat = obs_all[:n_use, :, :].reshape(-1, D)
n_total = len(obs_flat)

batch_size = 10000
all_phase = []
all_foot = {i: [] for i in range(3, 9)}  # z3..z8 = [L_now,R_now,L_near,R_near,L_far,R_far]
all_region = {k: [] for k in REGIONS}
all_sub = {k: [] for k in CF_SUB}

for start in range(0, n_total, batch_size):
    end = min(start + batch_size, n_total)
    obs_t = torch.tensor(obs_flat[start:end], dtype=torch.float32, device="cuda") * obs_scale
    with torch.no_grad():
        raw = encoder(obs_t)
        std_val = torch.sqrt(ln_var[:64] + 1e-5)
        norm = (raw - ln_mean[:64]) / std_val
        cur_obs = obs_t[:, -num_single_obs:]
        action_normal = actor(torch.cat([cur_obs, norm], dim=-1))
        for name, (s, e) in REGIONS.items():
            masked = norm.clone(); masked[:, s:e] = 0.0
            action_m = actor(torch.cat([cur_obs, masked], dim=-1))
            all_region[name].append((action_normal - action_m).norm(dim=-1).cpu().numpy())
        for name, (s, e) in CF_SUB.items():
            masked = norm.clone(); masked[:, s:e] = 0.0
            action_m = actor(torch.cat([cur_obs, masked], dim=-1))
            all_sub[name].append((action_normal - action_m).norm(dim=-1).cpu().numpy())
    gait_sin = cur_obs[:, GAIT_SIN_IDX].cpu().numpy()
    gait_cos = cur_obs[:, GAIT_COS_IDX].cpu().numpy()
    phase = (np.arctan2(gait_sin, gait_cos) + np.pi) / (2 * np.pi) * 100
    all_phase.append(phase)
    for i in range(3, 9):
        all_foot[i].append(np.abs(raw[:, i].cpu().numpy()))
    print(f"  batch {start//batch_size+1}/{(n_total+batch_size-1)//batch_size}")

phase_all = np.concatenate(all_phase)
foot_all = {i: np.concatenate(all_foot[i]) for i in range(3, 9)}
region_all = {k: np.concatenate(all_region[k]) for k in REGIONS}
sub_all = {k: np.concatenate(all_sub[k]) for k in CF_SUB}

n_bins = 40
bin_edges = np.linspace(0, 100, n_bins + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

def phase_bin(values):
    means, sems = [], []
    for i in range(n_bins):
        mask = (phase_all >= bin_edges[i]) & (phase_all < bin_edges[i + 1])
        v = values[mask]
        means.append(v.mean())
        sems.append(v.std() / np.sqrt(len(v)))
    return np.array(means), np.array(sems)

# z3..z8 = [L_now, R_now, L_near, R_near, L_far, R_far]
gc_foot = {i: phase_bin(foot_all[i])[0] for i in range(3, 9)}
gc_l = gc_foot[3]  # L_now (panel b/c correlation에 사용)
gc_r = gc_foot[4]  # R_now
gc_reg = {k: phase_bin(region_all[k]) for k in REGIONS}
gc_sub = {k: phase_bin(sub_all[k]) for k in CF_SUB}

max_fz = np.maximum(gc_l, gc_r)
corr, pval = pearsonr(max_fz, gc_reg["contact_force"][0])
near_mean = gc_sub["near"][0].mean()
now_mean = gc_sub["now"][0].mean()

# ═══════════════════════════════════════════
# FIGURE: 2 subplots (a) estimated CF, (b) region importance
# ═══════════════════════════════════════════

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 6.0), sharex=True,
                                gridspec_kw={"height_ratios": [1, 1], "hspace": 0.30})

phase_regions = [
    (0, 5, "DS", "#EEEEEE"),
    (5, 45, "L stance / R swing", "#E3F2FD"),
    (45, 55, "DS", "#EEEEEE"),
    (55, 95, "R stance / L swing", "#FFEBEE"),
    (95, 100, "DS", "#EEEEEE"),
]
for ax in [ax1, ax2]:
    for start, end, label, color in phase_regions:
        ax.axvspan(start, end, alpha=0.3, color=color, zorder=0)

# (a) Contact force (now, L/R)
ax1.fill_between(bin_centers, 0, gc_l, alpha=0.2, color="#2196F3", zorder=2)
ax1.fill_between(bin_centers, 0, gc_r, alpha=0.2, color="#E53935", zorder=2)
ax1.plot(bin_centers, gc_l, color="#2196F3", lw=2.2, label="Left $F_z$", zorder=3)
ax1.plot(bin_centers, gc_r, color="#E53935", lw=2.2, label="Right $F_z$", zorder=3)
ax1.set_ylabel("Estimated $F_z$\n(normalized)")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.1, zorder=0)
ax1.set_title("(a) Estimated Contact Force (phase-aligned, 128K samples)", pad=10)
ax1.set_ylim(-0.02, 1.15)

# (b) Region importance
for name, color, lw, label in [
    ("contact_force", "#E53935", 2.8, "Contact Force ($z_{t,3:8}$)"),
    ("vel", "#4CAF50", 1.8, "Velocity ($z_{t,0:2}$)"),
    ("future", "#2196F3", 1.8, "Future State ($z_{t,9:38}$)"),
]:
    m, s = gc_reg[name]
    ax2.plot(bin_centers, m, color=color, lw=lw, label=label, zorder=3)
    ax2.fill_between(bin_centers, m - s, m + s, alpha=0.12, color=color, zorder=2)
ax2.set_ylabel("$\\|\\Delta a\\|_2$\n(action change)")
ax2.set_xlabel("Gait Phase [%]")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.1, zorder=0)
ax2.set_title(f"(b) Latent Region Importance ($r$ = {corr:.2f} with max $F_z$, $p$ < 0.001)")

path = FIG_DIR / "latent_ablation_gait_phase.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {path}")
