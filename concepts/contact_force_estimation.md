# Contact Force Estimation (Latent Supervision)

> 논문 Section: Method → Contact Force Estimation 기반 보상 설계 → Contact Force Estimation
> 관련 코드: PPOFuture의 latent supervision

## 개념

Policy의 history encoder가 출력하는 latent representation $z_t \in \mathbb{R}^{64}$ 중 일부 영역($z_{3:9}$)을 시뮬레이터의 ground truth 지면 반력에 대해 supervised learning으로 학습시킨다. 이를 통해 실제 배포 시 proprioceptive 관측만으로 접촉력을 암묵적으로 추정할 수 있다.

## Latent 구성

| 영역 | 차원 | 추정 대상 | Supervision |
|------|------|---------|-------------|
| $z_{0:3}$ | 3D | base 선속도 | $\mathcal{L}_{\text{vel}} = \|z_{0:3} - v_{\text{gt}}\|^2$ |
| $z_{3:9}$ | 6D | **양 발 지면 반력** ($F_x, F_y, F_z \times 2$) | $\mathcal{L}_{\text{foot}} = \|z_{3:9} - F_{\text{gt}}\|^2$ |
| $z_{9:39}$ | 30D | privileged 상태 압축 | $\mathcal{L}_{\text{future}} = \|z_{9:39} - \bar{T}\|^2$ |
| $z_{39:64}$ | 25D | free latent | PPO gradient만 |

## QuietWalk과의 차이

| | QuietWalk | Ours |
|---|-----------|------|
| 추정 방법 | 별도 PINN predictor 사전 학습 → freeze | Latent supervision으로 policy와 jointly 학습 |
| 물리 constraint | Inverse-dynamics constraint (M, C, G 전체) | 물리 constraint 없음 — supervised loss만 |
| 학습 데이터 | 실제 로봇 force sensor insole (50 Hz) | 시뮬레이터 ground truth (privileged info) |
| 추정 대상 | vertical GRF만 ($f_z^L, f_z^R$) | 6D contact force ($F_x, F_y, F_z \times 2$) |
| 배포 시 | Frozen predictor 별도 실행 | Policy의 latent에 내재화 (추가 모듈 없음) |

## Virtual Spring Reward와의 연결

추정된 $z_{3:9}$의 $F_z$ 성분이 virtual spring reward의 $F_{z,i}$로 사용된다. 즉:
1. Encoder가 proprioceptive history로부터 접촉력을 추정
2. 추정된 접촉력이 virtual spring reward의 기준력 대비 목표 위치 계산에 사용
3. Policy가 이 reward를 최대화하도록 compliant 착지 동작을 학습

학습 시에는 시뮬레이터 ground truth를 사용하고, 배포 시에는 latent 추정값을 사용한다.
