#!/usr/bin/env python3
"""Integrated Gradients 기반 saliency 분석 (오프라인, IsaacLab 불필요).

collect_obs.py로 수집한 obs.npz + checkpoint로부터
latent 카테고리별 action attribution을 계산.

Usage:
  python3 scripts/saliency/compute_ig.py \
    --checkpoint <path_to_model.pt> \
    --obs data/saliency_analysis/no_push/obs.npz \
    --out data/saliency_analysis/no_push/saliency_summary.json

  # 또는 전체 조건 한번에:
  python3 scripts/saliency/compute_ig.py \
    --checkpoint <path> \
    --all  # data/saliency_analysis/{no_push,weak_push,strong_push} 자동 처리

필요: PyTorch + isaaclab_walker 소스 (PYTHONPATH에 추가)
  export PYTHONPATH=/home/piene/isaaclab5.2/isaaclab_walker/source/isaaclab_walker:$PYTHONPATH
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ── Latent 카테고리 정의 ──
LATENT_SLICES = {
    "vel":           (0, 3),
    "contact_force": (3, 9),
    "future":        (9, 39),
    "free":          (39, 64),
}

LATENT_DIM = 64


def parse_args():
    parser = argparse.ArgumentParser(description="Compute Integrated Gradients on latent→action")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path (.pt)")
    parser.add_argument("--obs", type=str, default=None, help="Single obs.npz file")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    parser.add_argument("--all", action="store_true",
                        help="Process all conditions in data/saliency_analysis/")
    parser.add_argument("--n_steps", type=int, default=25,
                        help="IG interpolation steps (default: 25)")
    parser.add_argument("--max_samples", type=int, default=2000,
                        help="Max observation samples to use (for speed)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda or cpu)")
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str):
    """Checkpoint에서 encoder + actor + normalizer를 추출.

    ActorCriticAdaptationFuture 클래스를 직접 import하지 않고,
    state_dict에서 네트워크 구조를 재구성.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # rsl_rl checkpoint는 "model_state_dict" key에 모델 가중치 저장
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    # Encoder 구조 추론 (encoder.0.weight, encoder.2.weight, ...)
    enc_keys = sorted([k for k in state_dict if k.startswith("encoder.")])
    enc_weight_keys = [k for k in enc_keys if k.endswith(".weight") and "normalizer" not in k]
    enc_layers = []
    for k in enc_weight_keys:
        w = state_dict[k]
        is_last = (k == enc_weight_keys[-1])
        enc_layers.append(nn.Linear(w.shape[1], w.shape[0]))
        if not is_last:
            enc_layers.append(nn.ELU())
    encoder = nn.Sequential(*enc_layers).to(device)

    # Actor 구조 추론
    act_keys = sorted([k for k in state_dict if k.startswith("actor.")])
    act_weight_keys = [k for k in act_keys if k.endswith(".weight")]
    act_layers = []
    for k in act_weight_keys:
        w = state_dict[k]
        is_last = (k == act_weight_keys[-1])
        act_layers.append(nn.Linear(w.shape[1], w.shape[0]))
        if not is_last:
            act_layers.append(nn.ELU())
    actor = nn.Sequential(*act_layers).to(device)

    # Load weights
    enc_state = {k.replace("encoder.", ""): v for k, v in state_dict.items()
                 if k.startswith("encoder.") and "normalizer" not in k}
    encoder.load_state_dict(enc_state)

    act_state = {k.replace("actor.", ""): v for k, v in state_dict.items()
                 if k.startswith("actor.")}
    actor.load_state_dict(act_state)

    # Obs normalizer (running mean/var for observations)
    normalizer_mean = None
    normalizer_var = None
    for k, v in state_dict.items():
        if "actor_obs_normalizer" in k and "mean" in k:
            normalizer_mean = v.to(device)
        if "actor_obs_normalizer" in k and "var" in k:
            normalizer_var = v.to(device)

    # Obs scale
    obs_scale = state_dict.get("policy_obs_scale", None)
    if obs_scale is not None:
        obs_scale = obs_scale.to(device)

    # Latent normalizer (per-region running normalization)
    latent_norm_mean = state_dict.get("latent_normalizer.running_mean", None)
    latent_norm_var = state_dict.get("latent_normalizer.running_var", None)
    has_latent_norm = latent_norm_mean is not None and latent_norm_var is not None
    if has_latent_norm:
        latent_norm_mean = latent_norm_mean.to(device)
        latent_norm_var = latent_norm_var.to(device)
        print("  [model] Latent normalizer detected — IG will use normalized latent")
    else:
        print("  [model] No latent normalizer — IG will use raw latent")

    # Single obs dim from actor input
    actor_input_dim = act_layers[0].in_features  # = num_single_obs + latent_dim
    num_single_obs = actor_input_dim - LATENT_DIM

    encoder.eval()
    actor.eval()

    return {
        "encoder": encoder,
        "actor": actor,
        "normalizer_mean": normalizer_mean,
        "normalizer_var": normalizer_var,
        "obs_scale": obs_scale,
        "num_single_obs": num_single_obs,
        "latent_norm_mean": latent_norm_mean,
        "latent_norm_var": latent_norm_var,
    }


def normalize_obs(obs: torch.Tensor, model: dict) -> torch.Tensor:
    """Apply running normalization + scale."""
    x = obs.clone()
    if model["normalizer_mean"] is not None and model["normalizer_var"] is not None:
        std = torch.sqrt(model["normalizer_var"] + 1e-8)
        x = (x - model["normalizer_mean"]) / std
    if model["obs_scale"] is not None:
        x = x * model["obs_scale"]
    return x


def apply_latent_normalization(
    latent: torch.Tensor,
    latent_norm_mean: torch.Tensor | None,
    latent_norm_var: torch.Tensor | None,
    epsilon: float = 1e-5,
) -> torch.Tensor:
    """Apply per-region running normalization to latent (same as LatentRunningNormalization)."""
    if latent_norm_mean is None or latent_norm_var is None:
        return latent
    mean = latent_norm_mean[:latent.shape[-1]]
    std = torch.sqrt(latent_norm_var[:latent.shape[-1]] + epsilon)
    return (latent - mean) / std


def compute_integrated_gradients(
    encoder: nn.Module,
    actor: nn.Module,
    obs_normalized: torch.Tensor,
    num_single_obs: int,
    n_steps: int = 25,
    latent_norm_mean: torch.Tensor | None = None,
    latent_norm_var: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrated Gradients: normalized_latent → action attribution.

    If latent normalizer is present, IG is computed on the normalized latent
    (which the actor actually receives), ensuring scale-fair comparison.

    Returns: (batch, latent_dim) — per-element attribution magnitude.
    """
    # Forward: obs → raw latent → normalized latent
    with torch.no_grad():
        latent_raw = encoder(obs_normalized)
        latent = apply_latent_normalization(latent_raw, latent_norm_mean, latent_norm_var)
    current_obs = obs_normalized[:, -num_single_obs:]

    # Baseline = zero (normalized space에서 zero = "평균 상태")
    baseline = torch.zeros_like(latent)

    alphas = torch.linspace(0, 1, n_steps + 1, device=latent.device)
    grad_sum = torch.zeros_like(latent)

    for alpha in alphas:
        interp_latent = baseline + alpha * (latent - baseline)
        interp_latent = interp_latent.detach().requires_grad_(True)

        actor_input = torch.cat([current_obs, interp_latent], dim=-1)
        actions = actor(actor_input)

        actions.sum().backward()
        grad_sum += interp_latent.grad.detach()

    ig = (latent - baseline) * grad_sum / (n_steps + 1)
    return ig.abs()


def aggregate_by_category(ig: torch.Tensor) -> dict[str, float]:
    """카테고리별 relative importance 계산.

    KeyEstimation 논문 방법:
    1. Element-wise importance: 전체 sample에 대해 합산
    2. Category importance: 카테고리 내 평균
    3. Relative importance: 전체 대비 비율
    """
    # Step 1: element-wise importance (sum over batch)
    elem_importance = ig.sum(dim=0)  # (64,)

    # Step 2: category importance (mean within category)
    cat_importance = {}
    for name, (start, end) in LATENT_SLICES.items():
        n_dims = end - start
        cat_importance[name] = elem_importance[start:end].sum().item() / n_dims

    # Step 3: relative importance (normalize to sum=1)
    total = sum(cat_importance.values())
    if total > 0:
        ratios = {k: v / total for k, v in cat_importance.items()}
    else:
        ratios = {k: 0.0 for k in cat_importance}

    return ratios


def process_condition(checkpoint_path: str, obs_path: str, out_path: str,
                      n_steps: int, max_samples: int, device: str):
    """단일 조건 처리."""
    print(f"\n  Loading obs: {obs_path}")
    data = np.load(obs_path, allow_pickle=True)
    obs_all = data["obs"]  # (T, N, obs_dim)
    push_force = float(data.get("push_force_N", 0.0))

    # Flatten (T, N) → (T*N, obs_dim) and subsample
    T, N, D = obs_all.shape
    obs_flat = obs_all.reshape(-1, D)
    if len(obs_flat) > max_samples:
        idx = np.random.default_rng(42).choice(len(obs_flat), max_samples, replace=False)
        obs_flat = obs_flat[idx]
    print(f"  obs shape: ({T}, {N}, {D}) → {len(obs_flat)} samples")

    # Load model
    print(f"  Loading model: {checkpoint_path}")
    model = load_model(checkpoint_path, device)

    # Normalize obs
    obs_tensor = torch.tensor(obs_flat, dtype=torch.float32, device=device)
    obs_norm = normalize_obs(obs_tensor, model)

    # Compute IG (with latent normalization if available)
    print(f"  Computing Integrated Gradients (n_steps={n_steps})...")
    ig = compute_integrated_gradients(
        model["encoder"], model["actor"], obs_norm,
        model["num_single_obs"], n_steps,
        latent_norm_mean=model["latent_norm_mean"],
        latent_norm_var=model["latent_norm_var"],
    )

    # Aggregate
    ratios = aggregate_by_category(ig)

    print(f"  Results:")
    for name, ratio in ratios.items():
        print(f"    {name:18s}: {ratio*100:.1f}%")

    # Save
    result = {
        **ratios,
        "_meta": {
            "push_force_N": push_force,
            "n_samples": len(obs_flat),
            "n_steps": n_steps,
            "checkpoint": checkpoint_path,
            "obs_file": obs_path,
        }
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_path}")


def main():
    args = parse_args()

    if args.all:
        # Process all conditions
        data_dir = Path(__file__).resolve().parent.parent.parent / "data" / "saliency_analysis"
        for cond in ["no_push", "weak_push", "strong_push"]:
            obs_path = data_dir / cond / "obs.npz"
            out_path = data_dir / cond / "saliency_summary.json"
            if obs_path.exists():
                process_condition(
                    args.checkpoint, str(obs_path), str(out_path),
                    args.n_steps, args.max_samples, args.device
                )
            else:
                print(f"\n  [skip] {obs_path} not found")
    else:
        if not args.obs or not args.out:
            print("Error: --obs and --out required (or use --all)")
            sys.exit(1)
        process_condition(
            args.checkpoint, args.obs, args.out,
            args.n_steps, args.max_samples, args.device
        )


if __name__ == "__main__":
    main()
