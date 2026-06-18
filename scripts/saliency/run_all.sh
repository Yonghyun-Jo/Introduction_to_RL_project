#!/bin/bash
# Saliency Analysis 전체 파이프라인
#
# Step 1: IsaacLab에서 obs 수집 (com1에서 실행)
# Step 2: IG 계산 (어디서든 실행 가능)
# Step 3: generate_all.py로 figure + table 생성
#
# Usage:
#   bash scripts/saliency/run_all.sh <checkpoint_path>

set -e

CHECKPOINT="${1:?Usage: $0 <checkpoint_path>}"
PAPER_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_DIR="$PAPER_DIR/data/saliency_analysis"
ISAAC_DIR="/home/piene/isaaclab5.2/isaaclab_walker"
TASK="Walker-Flat-Play"

echo "============================================"
echo "  Saliency Analysis Pipeline"
echo "  Checkpoint: $CHECKPOINT"
echo "  Paper dir:  $PAPER_DIR"
echo "============================================"

# ── Step 1: Collect observations ──
echo ""
echo "[Step 1] Collecting observations from IsaacLab..."
echo "  (이 단계는 IsaacLab 환경에서 실행해야 합니다)"
echo ""

cd "$ISAAC_DIR"

for FORCE in 0 30 60; do
    case $FORCE in
        0)  COND="no_push" ;;
        30) COND="weak_push" ;;
        60) COND="strong_push" ;;
    esac
    OUT="$DATA_DIR/$COND/obs.npz"

    if [ -f "$OUT" ]; then
        echo "  [skip] $OUT already exists"
    else
        echo "  Collecting: push_force=${FORCE}N → $COND"
        python "$PAPER_DIR/scripts/saliency/collect_obs.py" \
            --task "$TASK" \
            --checkpoint "$CHECKPOINT" \
            --push_force "$FORCE" \
            --num_envs 64 \
            --collect_steps 3000 \
            --out "$OUT"
    fi
done

# ── Step 2: Compute Integrated Gradients ──
echo ""
echo "[Step 2] Computing Integrated Gradients..."

cd "$PAPER_DIR"
python scripts/saliency/compute_ig.py \
    --checkpoint "$CHECKPOINT" \
    --all \
    --n_steps 25 \
    --max_samples 2000

# ── Step 3: Generate figures + tables ──
echo ""
echo "[Step 3] Generating figures and tables..."

python data/generate_all.py saliency

echo ""
echo "============================================"
echo "  Done! LaTeX 재컴파일하면 논문에 반영됩니다."
echo "============================================"
