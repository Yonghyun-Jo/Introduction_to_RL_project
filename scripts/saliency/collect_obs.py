#!/usr/bin/env python3
"""IsaacLab에서 saliency 분석용 observation history 수집.

play.py와 동일한 AppLauncher 패턴으로 실행.

Usage:
  cd /home/piene/isaaclab5.2/isaaclab_walker
  python /home/piene/Documents/Paper_write/KROS_isaaclab_walker/scripts/saliency/collect_obs.py \
    --task Walker-Flat-Play --num_envs 64 --headless \
    --checkpoint logs/rsl_rl/walker_flat/.../model_29998.pt \
    --push_force 0 \
    --out /home/piene/Documents/Paper_write/KROS_isaaclab_walker/data/saliency_analysis/no_push/obs.npz
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import os

# isaaclab_walker의 scripts/rsl_rl/ 를 path에 추가 (cli_args import용)
_script_dir = os.path.join(os.getcwd(), "scripts", "rsl_rl")
if os.path.isdir(_script_dir):
    sys.path.insert(0, _script_dir)

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Collect obs for saliency analysis")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--disable_fabric", action="store_true", default=False)
# saliency-specific args
parser.add_argument("--push_force", type=float, default=0.0, help="Push force [N] (0=no push)")
parser.add_argument("--push_duration", type=float, default=1.0, help="Push duration [s]")
parser.add_argument("--push_interval", type=float, default=3.0, help="Push interval [s] (default: 3s → ~20 pushes in 60s)")
parser.add_argument("--collect_steps", type=int, default=3000, help="Steps to collect (50Hz=60s)")
parser.add_argument("--warmup_steps", type=int, default=50)
parser.add_argument("--cmd_vx", type=float, default=0.3, help="Forward velocity command [m/s]")
parser.add_argument("--out", type=str, required=True, help="Output .npz path")
# rsl_rl + AppLauncher args
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import torch

import isaaclab_walker.tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner

try:
    from isaaclab_walker.algorithms.rsl_rl import P73OnPolicyRunner as OnPolicyRunner
    print("[INFO] Using custom P73OnPolicyRunner")
except ImportError:
    pass


def main():
    task_name = args_cli.task.split(":")[-1]
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(task_name, args_cli)

    # Load checkpoint
    resume_path = retrieve_file_path(args_cli.checkpoint)
    print(f"[collect] checkpoint: {resume_path}")

    # Create env
    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Load policy
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)
    policy_nn = ppo_runner.alg.policy
    policy_nn.eval()

    dt = env.unwrapped.step_dt
    push_steps = int(args_cli.push_duration / dt)
    interval_steps = int(args_cli.push_interval / dt)
    num_envs = args_cli.num_envs
    device = env.unwrapped.device

    # Set velocity command (0.3 m/s forward)
    try:
        cmd_term = env.unwrapped.command_manager._terms["base_velocity"]
        cmd_term.command[:, 0] = args_cli.cmd_vx
        cmd_term.command[:, 1] = 0.0
        cmd_term.command[:, 2] = 0.0
        cmd_term.time_left[:] = 1e6
        print(f"[collect] velocity command set: vx={args_cli.cmd_vx} m/s")
    except Exception as e:
        print(f"[warn] Could not set velocity command: {e}")
        print("        Robot may use env's default random command")

    expected_pushes = int(args_cli.collect_steps * dt / (args_cli.push_interval + args_cli.push_duration))
    print(f"[collect] task={args_cli.task}, push_force={args_cli.push_force}N, "
          f"envs={num_envs}, collect={args_cli.collect_steps} steps ({args_cli.collect_steps * dt:.0f}s)")
    print(f"[collect] dt={dt}s, push: {args_cli.push_duration}s on / {args_cli.push_interval}s off → ~{expected_pushes} pushes")
    print(f"[collect] cmd_vx={args_cli.cmd_vx} m/s")

    # Resolve foot body indices in the contact sensor (for ground-truth Fz)
    contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
    foot_body_names = ["L_Foot_Link", "R_Foot_Link"]
    try:
        sensor_body_names = list(contact_sensor.body_names)
        foot_ids = [sensor_body_names.index(n) for n in foot_body_names]
        print(f"[collect] contact-sensor foot ids: {dict(zip(foot_body_names, foot_ids))}")
    except Exception as e:
        print(f"[warn] could not resolve foot body ids ({e}); falling back to [0, 1]")
        foot_ids = [0, 1]

    # Storage
    all_obs = []
    all_push = []
    all_foot_fz = []  # ground-truth vertical contact force [L, R] in Newtons
    all_done = []     # episode-end flag aligned with stored obs (mask future windows)
    fall_count = 0
    total_resets = 0

    push_active = False
    push_timer = 0
    next_push_at = args_cli.warmup_steps + interval_steps
    push_force_vec = torch.zeros(num_envs, 3, device=device)

    obs = env.get_observations()
    total_steps = args_cli.warmup_steps + args_cli.collect_steps

    for step in range(total_steps):
        # Re-apply velocity command every step (prevent resample override)
        try:
            cmd_term = env.unwrapped.command_manager._terms["base_velocity"]
            cmd_term.command[:, 0] = args_cli.cmd_vx
            cmd_term.command[:, 1] = 0.0
            cmd_term.command[:, 2] = 0.0
            cmd_term.time_left[:] = 1e6
        except Exception:
            pass

        # Push control
        if args_cli.push_force > 0 and step >= args_cli.warmup_steps:
            if not push_active and step >= next_push_at:
                push_active = True
                push_timer = 0
                angle = torch.rand(num_envs, device=device) * 2 * 3.14159
                push_force_vec[:, 0] = args_cli.push_force * torch.cos(angle)
                push_force_vec[:, 1] = args_cli.push_force * torch.sin(angle)
                push_force_vec[:, 2] = 0.0

            if push_active:
                push_timer += 1
                try:
                    env.unwrapped.scene["robot"].write_root_link_force(push_force_vec)
                except Exception:
                    try:
                        robot = env.unwrapped.scene.articulations["robot"]
                        forces = torch.zeros(num_envs, robot.num_bodies, 3, device=device)
                        forces[:, 0, :] = push_force_vec
                        robot.set_external_force_and_torque(
                            forces, torch.zeros_like(forces)
                        )
                    except Exception as e:
                        if step == args_cli.warmup_steps + interval_steps:
                            print(f"[warn] Push apply failed: {e}")
                if push_timer >= push_steps:
                    push_active = False
                    push_force_vec.zero_()
                    try:
                        robot = env.unwrapped.scene.articulations["robot"]
                        forces = torch.zeros(num_envs, robot.num_bodies, 3, device=device)
                        robot.set_external_force_and_torque(forces, torch.zeros_like(forces))
                    except Exception:
                        pass
                    next_push_at = step + interval_steps

        with torch.inference_mode():
            actions = policy(obs)

        # Store obs after warmup
        if step >= args_cli.warmup_steps:
            policy_obs = policy_nn.get_actor_obs(obs)
            all_obs.append(policy_obs.detach().cpu().numpy())
            all_push.append(
                np.full(num_envs, 1.0 if push_active else 0.0, dtype=np.float32)
            )
            # Ground-truth vertical contact force at the SAME state as obs (before step)
            fz_lr = contact_sensor.data.net_forces_w[:, foot_ids, 2].abs()  # (num_envs, 2)
            all_foot_fz.append(fz_lr.detach().cpu().numpy())

        obs, _, dones, extras = env.step(actions)

        # Episode-end flag aligned with the obs stored above (same iteration)
        if step >= args_cli.warmup_steps:
            all_done.append(dones.bool().detach().cpu().numpy().astype(np.float32))

        # Fall detection (timeout은 제외)
        if step >= args_cli.warmup_steps:
            time_outs = extras.get("time_outs", torch.zeros_like(dones))
            actual_falls = dones.bool() & ~time_outs.bool()
            n_fall = actual_falls.sum().item()
            n_timeout = time_outs.sum().item() if isinstance(time_outs, torch.Tensor) else 0

            if n_timeout > 0:
                t_now = (step - args_cli.warmup_steps) * dt
                print(f"  [timeout] t={t_now:.1f}s: {int(n_timeout)} envs episode reset (normal)")
                total_resets += int(n_timeout)
            if n_fall > 0:
                fall_count += int(n_fall)
                total_resets += int(n_fall)
                t_now = (step - args_cli.warmup_steps) * dt
                print(f"  ⚠ FALL at t={t_now:.1f}s: {int(n_fall)} envs fell! "
                      f"(total falls: {fall_count})")

        if step >= args_cli.warmup_steps and (step - args_cli.warmup_steps) % 500 == 0:
            collected = step - args_cli.warmup_steps
            t_now = collected * dt
            print(f"  step {collected}/{args_cli.collect_steps} ({t_now:.0f}s)")

        if not simulation_app.is_running():
            break

    # Summary
    print(f"\n  Episode timeouts (normal): {total_resets - fall_count}")
    if fall_count > 0:
        print(f"  ⚠ ACTUAL FALLS: {fall_count} (across {num_envs} envs, {args_cli.collect_steps * dt:.0f}s)")
        print(f"    Fall rate: {fall_count / num_envs:.2f} per env")
    else:
        print(f"  ✓ No actual falls across {num_envs} envs")

    # Save
    obs_array = np.stack(all_obs, axis=0)
    push_array = np.stack(all_push, axis=0)
    foot_fz_array = np.stack(all_foot_fz, axis=0)  # (T, N, 2) = [L_Fz, R_Fz] in Newtons
    done_array = np.stack(all_done, axis=0)        # (T, N)

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    np.savez_compressed(
        args_cli.out,
        obs=obs_array,
        push=push_array,
        foot_fz=foot_fz_array,
        foot_fz_layout="[L_Fz, R_Fz] in Newtons (world vertical, =GRF on flat ground)",
        done=done_array,
        push_force_N=args_cli.push_force,
        push_duration_s=args_cli.push_duration,
        push_interval_s=args_cli.push_interval,
        dt=dt,
        num_envs=num_envs,
        checkpoint=str(resume_path),
        task=args_cli.task,
    )
    print(f"\n[collect] Saved: {args_cli.out}")
    print(f"  obs shape: {obs_array.shape}")
    print(f"  foot_fz shape: {foot_fz_array.shape}  (mean L={foot_fz_array[...,0].mean():.1f}N R={foot_fz_array[...,1].mean():.1f}N)")
    print(f"  push_active ratio: {push_array.mean():.1%}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
