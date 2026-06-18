#!/usr/bin/env python3
"""논문 figure + LaTeX table 자동 생성 마스터 스크립트.

Usage:
  python3 data/generate_all.py                  # 전체 생성
  python3 data/generate_all.py contact_force    # 특정 실험만
  python3 data/generate_all.py --list           # 등록된 실험 목록

데이터 교체 후 이 스크립트만 실행하면 figures/ 와 tables/ 가 업데이트되고,
LaTeX 재컴파일하면 논문이 반영됨.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 프로젝트 루트
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "figures"
TABLE_DIR = PROJECT_ROOT / "tables"

# ── 실험 모듈 registry ──
# 새 실험 추가 시: experiments/ 에 모듈 만들고 여기 등록
EXPERIMENT_REGISTRY: dict[str, str] = {
    "contact_force": "contact_force_comparison",
    "saliency":      "saliency_analysis",
    # "actuator":      "actuator_ablation",      # 나중에 추가
}


def run_experiment(name: str, exp_dir_name: str):
    """개별 실험 모듈 실행."""
    exp_dir = DATA_DIR / exp_dir_name
    config_path = exp_dir / "config.yaml"

    if not config_path.exists():
        print(f"[skip] {name}: config.yaml not found in {exp_dir}")
        return False

    # 동적 import 대신 각 실험별 generate 함수 호출
    # 현재는 contact_force만 있으므로 직접 호출
    if name == "contact_force":
        from experiments.contact_force import generate
        generate(exp_dir, FIG_DIR, TABLE_DIR)
        return True
    elif name == "saliency":
        from experiments.saliency import generate
        generate(exp_dir, FIG_DIR, TABLE_DIR)
        return True
    else:
        print(f"[skip] {name}: generator not implemented yet")
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate all paper figures and tables")
    parser.add_argument("experiments", nargs="*", help="Specific experiments to run (default: all)")
    parser.add_argument("--list", action="store_true", help="List registered experiments")
    args = parser.parse_args()

    if args.list:
        print("Registered experiments:")
        for name, dirname in EXPERIMENT_REGISTRY.items():
            cfg = DATA_DIR / dirname / "config.yaml"
            status = "✓" if cfg.exists() else "✗ (no config)"
            print(f"  {name:20s} → data/{dirname}/  {status}")
        return

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    targets = args.experiments if args.experiments else list(EXPERIMENT_REGISTRY.keys())
    results = {}

    for name in targets:
        if name not in EXPERIMENT_REGISTRY:
            print(f"[error] Unknown experiment: {name}")
            print(f"  Available: {', '.join(EXPERIMENT_REGISTRY.keys())}")
            sys.exit(1)

        print(f"\n{'='*60}")
        print(f"  Generating: {name}")
        print(f"{'='*60}")
        ok = run_experiment(name, EXPERIMENT_REGISTRY[name])
        results[name] = ok

    # Summary
    print(f"\n{'='*60}")
    print("  Summary")
    print(f"{'='*60}")
    for name, ok in results.items():
        print(f"  {'✓' if ok else '✗'} {name}")
    print(f"\n  Figures → {FIG_DIR}/")
    print(f"  Tables  → {TABLE_DIR}/")
    print(f"\n  LaTeX 재컴파일하면 논문에 반영됩니다.")


if __name__ == "__main__":
    # data/ 디렉토리를 path에 추가 (experiments 모듈 import용)
    sys.path.insert(0, str(DATA_DIR))
    main()
