# Experiment Data Pipeline

## 구조

```
data/
├── generate_all.py                   # 마스터 스크립트 (figures/ + tables/ 생성)
├── experiments/                      # 실험별 생성 모듈
│   ├── __init__.py
│   └── contact_force.py
│
├── contact_force_comparison/         # 실험 1: 3-policy 접촉력 비교
│   ├── config.yaml                   # 조건 정의 (라벨, 색상, 원본경로)
│   ├── baseline_no_est/
│   │   ├── mujoco.csv
│   │   ├── contact_force.csv
│   │   └── plots/
│   ├── dwm_velocity_tracking/
│   │   └── ...
│   └── future_contact_est/
│       └── ...
│
└── (추가 실험)/                       # 같은 패턴으로 확장
    ├── config.yaml
    └── ...
```

## 사용법

### 논문 figure + table 전체 생성
```bash
cd KROS_isaaclab_walker
python3 data/generate_all.py
```

### 특정 실험만
```bash
python3 data/generate_all.py contact_force
```

### 등록된 실험 목록
```bash
python3 data/generate_all.py --list
```

## 데이터 교체 워크플로

1. 실험 재수행 후 해당 폴더의 `mujoco.csv`, `contact_force.csv` 교체
2. `python3 data/generate_all.py` 실행
3. LaTeX 재컴파일
4. 논문 자동 업데이트 완료

## 새 실험 추가

1. `data/<실험명>/` 폴더 생성 + `config.yaml` 작성
2. `data/experiments/<실험명>.py` 에 `generate(exp_dir, fig_dir, table_dir)` 함수 구현
3. `data/generate_all.py` 의 `EXPERIMENT_REGISTRY`에 등록
4. `sections/experiments.tex` 에서 `\input{tables/...}`, `\includegraphics{figures/...}` 추가

## 출력 경로

- `figures/` → PDF 플롯 (LaTeX에서 `\includegraphics`로 참조)
- `tables/`  → LaTeX table snippet (`\input`으로 참조, 직접 수정 금지)
