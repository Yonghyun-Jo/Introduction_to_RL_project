#!/usr/bin/env python3
"""Zero-out perturbation 분석 v2.

분석 1: 접촉력 크기 구간별 (Low/Mid/High Fz) — 각 영역 zero-out 시 action 변화량
분석 2: contact force sub-region (now/near/far) 분리 zero-out

Usage:
  conda run -n p73 python scripts/saliency/compute_zeroout.py \
    --checkpoint <path> \
    --obs data/saliency_analysis/no_push/obs.npz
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

LATENT_SLICES = {
    "vel":           (0, 3),
    "contact_force": (3, 9),
    "future":        (9, 39),
    "free":          (39, 64),
}

CF_SUB_SLICES = {
    "cf_now":  (3, 5),   # L_Fz_now, R_Fz_now
    "cf_near": (5, 7),   # L_Fz_near_avg, R_Fz_near_avg
    "cf_far":  (7, 9),   # L_Fz_far_avg, R_Fz_far_avg
}

LATENT_DIM = 64


def parse_args():
    parser = argparse.ArgumentParser(description="Zero-out perturbation analysis v2")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--obs", required=True)
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))

    def build_net(prefix):
        wkeys = sorted([k for k in state_dict if k.startswith(prefix) and ".weight" in k and "normalizer" not in k])
        layers = []
        for k in wkeys:
            w = state_dict[k]
            layers.append(nn.Linear(w.shape[1], w.shape[0]))
            if k != wkeys[-1]:
                layers.append(nn.ELU())
        net = nn.Sequential(*layers).to(device)
        sd = {k.replace(prefix, ""): v for k, v in state_dict.items()
              if k.startswith(prefix) and "normalizer" not in k}
        net.load_state_dict(sd)
        net.eval()
        return net

    encoder = build_net("encoder.")
    actor = build_net("actor.")
    obs_scale = state_dict.get("policy_obs_scale", torch.ones(470)).to(device)
    latent_norm_mean = state_dict.get("latent_normalizer.running_mean", None)
    latent_norm_var = state_dict.get("latent_normalizer.running_var", None)
    if latent_norm_mean is not None:
        latent_norm_mean = latent_norm_mean.to(device)
        latent_norm_var = latent_norm_var.to(device)
    actor_input_dim = list(actor.children())[0].in_features
    num_single_obs = actor_input_dim - LATENT_DIM
    return {
        "encoder": encoder, "actor": actor, "obs_scale": obs_scale,
        "latent_norm_mean": latent_norm_mean, "latent_norm_var": latent_norm_var,
        "num_single_obs": num_single_obs,
    }


def normalize_latent(latent, mean, var, eps=1e-5):
    if mean is None:
        return latent
    std = torch.sqrt(var[:latent.shape[-1]] + eps)
    return (latent - mean[:latent.shape[-1]]) / std


def compute_all_zeroouts(model, obs_tensor):
    """모든 zero-out 변형을 한 번에 계산."""
    encoder, actor = model["encoder"], model["actor"]
    num_single_obs = model["num_single_obs"]
    obs_scaled = obs_tensor * model["obs_scale"]

    with torch.no_grad():
        latent_raw = encoder(obs_scaled)
        latent_norm = normalize_latent(latent_raw, model["latent_norm_mean"], model["latent_norm_var"])
        current_obs = obs_scaled[:, -num_single_obs:]
        action_normal = actor(torch.cat([current_obs, latent_norm], dim=-1))

        # 분석 1: 4개 영역 각각 zero-out
        region_results = {}
        for name, (s, e) in LATENT_SLICES.items():
            masked = latent_norm.clone()
            masked[:, s:e] = 0.0
            action_masked = actor(torch.cat([current_obs, masked], dim=-1))
            region_results[name] = (action_normal - action_masked).norm(dim=-1).cpu().numpy()

        # 분석 2: contact force sub-region (now/near/far) 각각 zero-out
        sub_results = {}
        for name, (s, e) in CF_SUB_SLICES.items():
            masked = latent_norm.clone()
            masked[:, s:e] = 0.0
            action_masked = actor(torch.cat([current_obs, masked], dim=-1))
            sub_results[name] = (action_normal - action_masked).norm(dim=-1).cpu().numpy()

    # 추정 접촉력 (raw, 양발 합산)
    total_fz = (latent_raw[:, 3].abs() + latent_raw[:, 4].abs()).cpu().numpy()

    return region_results, sub_results, total_fz


def classify_by_force(total_fz):
    """접촉력 크기로 3구간 분류."""
    p33 = np.percentile(total_fz, 33)
    p66 = np.percentile(total_fz, 66)
    labels = np.empty(len(total_fz), dtype="U10")
    labels[total_fz < p33] = "low"
    labels[(total_fz >= p33) & (total_fz < p66)] = "mid"
    labels[total_fz >= p66] = "high"
    return labels, p33, p66


# ═══════════════════════════════════════════════════════════════
# Plot 1: 접촉력 구간별 bar chart
# ═══════════════════════════════════════════════════════════════

def plot_force_level_bar(region_results, total_fz, fig_dir: Path):
    """접촉력 Low/Mid/High 구간별 각 영역의 zero-out action 변화량."""
    labels, p33, p66 = classify_by_force(total_fz)
    level_order = ["low", "mid", "high"]
    level_labels = [f"Low $F_z$\n(<{p33:.2f})", f"Mid $F_z$\n({p33:.2f}~{p66:.2f})", f"High $F_z$\n(>{p66:.2f})"]

    region_names = ["vel", "contact_force", "future", "free"]
    region_labels = ["Velocity", "Contact Force", "Future State", "Free Latent"]
    region_colors = ["#4CAF50", "#E53935", "#2196F3", "#9E9E9E"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(level_order))
    width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    for i, (rname, rlabel, rcolor) in enumerate(zip(region_names, region_labels, region_colors)):
        means, sems = [], []
        for level in level_order:
            mask = labels == level
            vals = region_results[rname][mask]
            means.append(vals.mean())
            sems.append(vals.std() / np.sqrt(len(vals)))
        ax.bar(x + offsets[i], means, width, yerr=sems,
               label=rlabel, color=rcolor, alpha=0.85, capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels(level_labels, fontsize=10)
    ax.set_ylabel("$\\|\\Delta a\\|_2$ (action change from zero-out)", fontsize=11)
    ax.set_title("Action Sensitivity by Contact Force Level", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = fig_dir / "zeroout_by_force_level.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {path.name}")


# ═══════════════════════════════════════════════════════════════
# Plot 2: now vs near vs far 분리 zero-out
# ═══════════════════════════════════════════════════════════════

def plot_cf_sub_bar(sub_results, total_fz, fig_dir: Path):
    """Contact force sub-region (now/near/far) zero-out — 접촉력 구간별."""
    labels, p33, p66 = classify_by_force(total_fz)
    level_order = ["low", "mid", "high"]
    level_labels = [f"Low $F_z$", f"Mid $F_z$", f"High $F_z$"]

    sub_names = ["cf_now", "cf_near", "cf_far"]
    sub_labels = ["Current $F_z$\n(now)", "Near Future\n(20-100ms)", "Far Future\n(100-200ms)"]
    sub_colors = ["#E53935", "#FF7043", "#FFAB91"]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(level_order))
    width = 0.22
    offsets = np.array([-1, 0, 1]) * width

    for i, (sname, slabel, scolor) in enumerate(zip(sub_names, sub_labels, sub_colors)):
        means, sems = [], []
        for level in level_order:
            mask = labels == level
            vals = sub_results[sname][mask]
            means.append(vals.mean())
            sems.append(vals.std() / np.sqrt(len(vals)))
        ax.bar(x + offsets[i], means, width, yerr=sems,
               label=slabel, color=scolor, alpha=0.85, capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels(level_labels, fontsize=11)
    ax.set_ylabel("$\\|\\Delta a\\|_2$ (action change from zero-out)", fontsize=11)
    ax.set_title("Contact Force Sub-region Sensitivity: Now vs Near vs Far", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = fig_dir / "zeroout_cf_sub_by_force.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {path.name}")


# ═══════════════════════════════════════════════════════════════
# Plot 3: 접촉력 연속 binned plot (contact force 영역만)
# ═══════════════════════════════════════════════════════════════

def plot_force_vs_importance(region_results, sub_results, total_fz, fig_dir: Path):
    """접촉력 크기 vs action 변화량 — binned line plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    bins = np.linspace(np.percentile(total_fz, 1), np.percentile(total_fz, 99), 25)

    def binned_stats(values):
        centers, means, sems = [], [], []
        for i in range(len(bins) - 1):
            mask = (total_fz >= bins[i]) & (total_fz < bins[i + 1])
            if mask.sum() > 20:
                centers.append((bins[i] + bins[i + 1]) / 2)
                means.append(values[mask].mean())
                sems.append(values[mask].std() / np.sqrt(mask.sum()))
        return np.array(centers), np.array(means), np.array(sems)

    # (a) 4개 영역 비교
    for rname, rlabel, rcolor in [
        ("vel", "Velocity", "#4CAF50"),
        ("contact_force", "Contact Force", "#E53935"),
        ("future", "Future State", "#2196F3"),
        ("free", "Free Latent", "#9E9E9E"),
    ]:
        c, m, s = binned_stats(region_results[rname])
        ax1.plot(c, m, "-o", color=rcolor, lw=1.5, markersize=3, label=rlabel)
        ax1.fill_between(c, m - s, m + s, alpha=0.15, color=rcolor)

    ax1.set_xlabel("Estimated Total $F_z$ (normalized)", fontsize=11)
    ax1.set_ylabel("$\\|\\Delta a\\|_2$", fontsize=11)
    ax1.set_title("(a) All Regions by Force Level", fontsize=12)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.2)

    # (b) CF sub-regions (now/near/far)
    for sname, slabel, scolor in [
        ("cf_now", "Current $F_z$ (now)", "#E53935"),
        ("cf_near", "Near Future (20-100ms)", "#FF7043"),
        ("cf_far", "Far Future (100-200ms)", "#FFAB91"),
    ]:
        c, m, s = binned_stats(sub_results[sname])
        ax2.plot(c, m, "-o", color=scolor, lw=1.5, markersize=3, label=slabel)
        ax2.fill_between(c, m - s, m + s, alpha=0.15, color=scolor)

    ax2.set_xlabel("Estimated Total $F_z$ (normalized)", fontsize=11)
    ax2.set_ylabel("$\\|\\Delta a\\|_2$", fontsize=11)
    ax2.set_title("(b) Contact Force Sub-regions by Force Level", fontsize=12)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.2)

    fig.tight_layout()
    path = fig_dir / "zeroout_force_vs_importance.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {path.name}")


# ═══════════════════════════════════════════════════════════════
# Plot 4: 시계열 (접촉력 + action 변화량 동기화)
# ═══════════════════════════════════════════════════════════════

def plot_timeseries(region_results, sub_results, total_fz, foot6_raw, fig_dir: Path, n_steps=300):
    """시계열: 추정 접촉력 + zero-out action 변화량."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                              gridspec_kw={"height_ratios": [1, 1, 1]})
    t = np.arange(n_steps) * 0.02

    # (a) 추정 접촉력
    axes[0].plot(t, np.abs(foot6_raw[:n_steps, 0]), color="#2196F3", lw=1.0, label="Left $F_z$ (now)")
    axes[0].plot(t, np.abs(foot6_raw[:n_steps, 1]), color="#E53935", lw=1.0, label="Right $F_z$ (now)")
    axes[0].set_ylabel("Estimated $F_z$\n(normalized)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(True, alpha=0.2)
    axes[0].set_title("(a) Estimated Contact Force from Latent $z_{3:9}$")

    # (b) 4영역 zero-out action 변화량
    axes[1].plot(t, region_results["contact_force"][:n_steps], color="#E53935", lw=1.5, label="Contact Force")
    axes[1].plot(t, region_results["vel"][:n_steps], color="#4CAF50", lw=1.0, alpha=0.7, label="Velocity")
    axes[1].plot(t, region_results["future"][:n_steps], color="#2196F3", lw=1.0, alpha=0.7, label="Future")
    axes[1].set_ylabel("$\\|\\Delta a\\|_2$")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(True, alpha=0.2)
    axes[1].set_title("(b) Action Change from Region Zero-out")

    # (c) CF sub-region (now/near/far)
    axes[2].plot(t, sub_results["cf_now"][:n_steps], color="#E53935", lw=1.5, label="Now")
    axes[2].plot(t, sub_results["cf_near"][:n_steps], color="#FF7043", lw=1.2, label="Near (20-100ms)")
    axes[2].plot(t, sub_results["cf_far"][:n_steps], color="#FFAB91", lw=1.2, label="Far (100-200ms)")
    axes[2].set_ylabel("$\\|\\Delta a\\|_2$")
    axes[2].set_xlabel("Time [s]")
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(True, alpha=0.2)
    axes[2].set_title("(c) Contact Force Sub-region Zero-out: Now vs Near vs Far")

    fig.tight_layout()
    path = fig_dir / "zeroout_timeseries.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {path.name}")


def main():
    args = parse_args()
    fig_dir = Path(__file__).resolve().parent.parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)

    print(f"Loading obs: {args.obs}")
    data = np.load(args.obs, allow_pickle=True)
    obs_all = data["obs"]
    T, N, D = obs_all.shape
    obs_flat = obs_all.reshape(-1, D)
    if len(obs_flat) > args.max_samples:
        idx = np.random.default_rng(42).choice(len(obs_flat), args.max_samples, replace=False)
        obs_flat = obs_flat[idx]
    print(f"  samples: {len(obs_flat)}")

    print(f"Loading model: {args.checkpoint}")
    model = load_model(args.checkpoint, args.device)
    obs_tensor = torch.tensor(obs_flat, dtype=torch.float32, device=args.device)

    print("Computing zero-out perturbations...")
    region_results, sub_results, total_fz = compute_all_zeroouts(model, obs_tensor)

    # Get raw foot6 for timeseries plot
    with torch.no_grad():
        latent_raw = model["encoder"](obs_tensor * model["obs_scale"])
    foot6_raw = latent_raw[:, 3:9].cpu().numpy()

    # ── Stats: 접촉력 구간별 ──
    labels, p33, p66 = classify_by_force(total_fz)
    print(f"\n{'='*65}")
    print(f"  Analysis 1: Zero-out by Contact Force Level")
    print(f"  Thresholds: Low < {p33:.3f} | Mid {p33:.3f}~{p66:.3f} | High > {p66:.3f}")
    print(f"{'='*65}")
    header = f"  {'Region':<18s}{'Low Fz':>10s}{'Mid Fz':>10s}{'High Fz':>10s}{'High/Low':>10s}"
    print(header)
    print(f"  {'-'*58}")
    for rname in ["vel", "contact_force", "future", "free"]:
        vals = [region_results[rname][labels == l].mean() for l in ["low", "mid", "high"]]
        ratio = vals[2] / vals[0] if vals[0] > 0 else float("inf")
        print(f"  {rname:<18s}{vals[0]:>10.4f}{vals[1]:>10.4f}{vals[2]:>10.4f}{ratio:>10.2f}x")

    print(f"\n{'='*65}")
    print(f"  Analysis 2: CF Sub-region (Now/Near/Far) by Force Level")
    print(f"{'='*65}")
    header = f"  {'Sub-region':<18s}{'Low Fz':>10s}{'Mid Fz':>10s}{'High Fz':>10s}{'High/Low':>10s}"
    print(header)
    print(f"  {'-'*58}")
    for sname in ["cf_now", "cf_near", "cf_far"]:
        vals = [sub_results[sname][labels == l].mean() for l in ["low", "mid", "high"]]
        ratio = vals[2] / vals[0] if vals[0] > 0 else float("inf")
        print(f"  {sname:<18s}{vals[0]:>10.4f}{vals[1]:>10.4f}{vals[2]:>10.4f}{ratio:>10.2f}x")

    print(f"\n  Sample counts: low={np.sum(labels=='low')}, mid={np.sum(labels=='mid')}, high={np.sum(labels=='high')}")

    # ── Generate figures ──
    print("\nGenerating figures...")
    plot_force_level_bar(region_results, total_fz, fig_dir)
    plot_cf_sub_bar(sub_results, total_fz, fig_dir)
    plot_force_vs_importance(region_results, sub_results, total_fz, fig_dir)
    plot_timeseries(region_results, sub_results, total_fz, foot6_raw, fig_dir)

    # ── Save summary ──
    summary = {"by_force_level": {}, "cf_sub_by_force_level": {}}
    for level in ["low", "mid", "high"]:
        mask = labels == level
        summary["by_force_level"][level] = {rname: float(region_results[rname][mask].mean()) for rname in LATENT_SLICES}
        summary["cf_sub_by_force_level"][level] = {sname: float(sub_results[sname][mask].mean()) for sname in CF_SUB_SLICES}
    summary["force_thresholds"] = {"p33": float(p33), "p66": float(p66)}
    summary["_meta"] = {"checkpoint": args.checkpoint, "obs_file": args.obs, "n_samples": len(obs_flat)}

    out_path = Path(args.obs).parent / "zeroout_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {out_path}")
    print(f"  Figures → {fig_dir}/")


if __name__ == "__main__":
    main()
