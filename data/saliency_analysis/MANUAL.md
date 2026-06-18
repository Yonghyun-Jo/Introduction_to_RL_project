# Saliency Analysis 실험 매뉴얼

## 실험 목적

CF-Est 정책이 contact force estimation (latent $z_{3:9}$)을 **실제로 활용하는지** 정량적으로 검증.
Integrated Gradients로 latent → action 기여도를 분석하여,
외란 강도가 증가할수록 contact force 영역의 중요도가 증가하는지 확인.

## 실험 개요

```
하나의 학습된 CF-Est 정책 (checkpoint)
  → 3가지 play 조건 (push만 다름)
    → 각 조건에서 obs 수집
      → IG 계산 → figure + table 생성
```

**핵심: 학습은 한 번만. play 조건만 바꿔서 데이터 3개 수집.**

## 전제 조건

- 학습 완료된 CF-Est checkpoint (contact force estimation + virtual spring reward 포함)
- IsaacLab 환경 실행 가능한 컴퓨터 (com1)

## 3가지 play 조건

| 조건 | push 크기 | push 지속 | push 간격 | 의미 |
|---|---|---|---|---|
| `no_push` | 0 N | — | — | 정상 보행 (baseline) |
| `weak_push` | 30 N | 1.0 s | 5~10 s | 학습 시 push 하한 수준 |
| `strong_push` | 60 N | 1.0 s | 5~10 s | 학습 시 push 상한 수준 |

## 실행 방법

### 방법 A: 한 번에 전부 (추천)

```bash
cd /home/piene/Documents/Paper_write/KROS_isaaclab_walker
bash scripts/saliency/run_all.sh <checkpoint_path>
```

이 스크립트가 자동으로:
1. IsaacLab에서 3개 조건의 obs 수집 → `data/saliency_analysis/*/obs.npz`
2. Integrated Gradients 계산 → `data/saliency_analysis/*/saliency_summary.json`
3. figure + table 생성 → `figures/saliency_bar_chart.png` + `tables/tab_saliency.tex`

### 방법 B: 단계별 수동 실행

#### Step 1: obs 수집 (IsaacLab 필요, com1에서 실행)

```bash
cd /home/piene/isaaclab5.2/isaaclab_walker

PAPER=/home/piene/Documents/Paper_write/KROS_isaaclab_walker
CKPT=<학습된_CF-Est_checkpoint_경로>

# 조건 1: push 없음
python $PAPER/scripts/saliency/collect_obs.py \
  --task Walker-Flat-Play \
  --checkpoint $CKPT \
  --push_force 0 \
  --num_envs 64 --collect_steps 3000 \
  --out $PAPER/data/saliency_analysis/no_push/obs.npz

# 조건 2: 30N push
python $PAPER/scripts/saliency/collect_obs.py \
  --task Walker-Flat-Play \
  --checkpoint $CKPT \
  --push_force 30 \
  --num_envs 64 --collect_steps 3000 \
  --out $PAPER/data/saliency_analysis/weak_push/obs.npz

# 조건 3: 60N push
python $PAPER/scripts/saliency/collect_obs.py \
  --task Walker-Flat-Play \
  --checkpoint $CKPT \
  --push_force 60 \
  --num_envs 64 --collect_steps 3000 \
  --out $PAPER/data/saliency_analysis/strong_push/obs.npz
```

- 64 env × 3000 step = 192,000 samples per condition
- 50Hz 기준 약 60초 보행
- 소요 시간: 조건당 약 2~3분

#### Step 2: IG 계산 (IsaacLab 불필요, 어디서든 실행)

```bash
cd /home/piene/Documents/Paper_write/KROS_isaaclab_walker

# 전체 조건 한번에
python scripts/saliency/compute_ig.py \
  --checkpoint $CKPT \
  --all \
  --n_steps 25 \
  --max_samples 2000

# 또는 개별 조건
python scripts/saliency/compute_ig.py \
  --checkpoint $CKPT \
  --obs data/saliency_analysis/no_push/obs.npz \
  --out data/saliency_analysis/no_push/saliency_summary.json
```

- max_samples=2000: 192,000 중 2,000개 랜덤 샘플링 (IG 계산 속도)
- 필요 시 늘려도 됨 (결과 안정성 ↑, 시간 ↑)

#### Step 3: figure + table 생성

```bash
cd /home/piene/Documents/Paper_write/KROS_isaaclab_walker
python data/generate_all.py saliency
```

출력:
- `figures/saliency_bar_chart.png` — stacked bar chart
- `tables/tab_saliency.tex` — LaTeX table (experiments.tex에서 `\input`으로 참조)

## 출력 파일 구조

```
data/saliency_analysis/
├── config.yaml
├── MANUAL.md                    # 이 파일
├── no_push/
│   ├── obs.npz                  # Step 1 출력 (obs history 192K samples)
│   └── saliency_summary.json   # Step 2 출력 (attribution ratios)
├── weak_push/
│   ├── obs.npz
│   └── saliency_summary.json
└── strong_push/
    ├── obs.npz
    └── saliency_summary.json
```

### saliency_summary.json 형식

```json
{
  "vel": 0.65,
  "contact_force": 0.08,
  "future": 0.18,
  "free": 0.09,
  "_meta": {
    "push_force_N": 0,
    "n_samples": 2000,
    "n_steps": 25,
    "checkpoint": "/path/to/model.pt",
    "obs_file": "data/saliency_analysis/no_push/obs.npz"
  }
}
```

4개 카테고리의 값 합 = 1.0 (relative importance).

## 기대 결과

| 카테고리 | No Push | 30N Push | 60N Push |
|---|---|---|---|
| Velocity (0:3) | 60-70% ← 지배적 | 50-60% | 40-50% ← 감소 |
| **Contact Force (3:9)** | 5-10% | 15-20% | **25-35% ← 증가** |
| Future (9:39) | 15-20% | 15-20% | 15-20% |
| Free (39:64) | 5-10% | 8-12% | 8-12% |

**핵심 기대**: push 증가 → Contact Force importance 급증

이 결과가 나오면 논문에서:
> "정책이 contact force estimation을 외란 대응에 적극적으로 활용하며,
>  이것이 5.4절의 접촉력 피크 억제 효과의 원인이다."

## 실험 재수행 시

1. 새 checkpoint 준비
2. `data/saliency_analysis/*/obs.npz` 삭제 (또는 덮어쓰기)
3. `bash scripts/saliency/run_all.sh <new_checkpoint>` 실행
4. LaTeX 재컴파일 → 논문 자동 업데이트

## 트러블슈팅

### IsaacLab import 에러
`collect_obs.py`는 isaaclab 환경에서 실행해야 함.
```bash
cd /home/piene/isaaclab5.2/isaaclab_walker  # 반드시 이 위치에서
```

### IG 계산 시 모델 로드 에러
`compute_ig.py`는 checkpoint의 state_dict에서 네트워크 구조를 자동 추론.
ActorCriticAdaptationFuture 구조가 아닌 checkpoint는 지원하지 않음.

### 데이터 없이 테스트
```bash
python data/generate_all.py saliency
```
데이터 없으면 placeholder 값으로 figure 생성 (구조 확인용).
