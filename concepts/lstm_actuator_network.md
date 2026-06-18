# LSTM Actuator Network

> 논문 Section: Method → Real-to-Sim Actuator Modeling → LSTM Actuator Network
> 관련 코드: isaaclab_walker의 actuator model

## 개념

시뮬레이터의 단순화된 actuator 모델(PD controller)이 실제 모터의 비선형 특성을 반영하지 못하는 문제를 해결하기 위해, 각 관절별로 독립적인 LSTM 네트워크를 학습하여 실제 actuator의 토크 응답을 모사한다.

## 배경: 왜 PD 모델로는 부족한가

P73 Walker의 실제 actuator 동역학은 다음을 포함:
- **감속기 마찰**: 비선형, 방향 의존적
- **4-bar linkage**: 무릎/발목의 angle-dependent 토크 전달비
- **BEMF clipping**: 고속 영역에서 back-EMF에 의한 토크 제한
- **좌우 비대칭**: HipYaw 등에서 L/R 2.4× 차이 (제조 공차)

선형 모델 $I_a \ddot{q} + d\dot{q} = \tau$로는 이를 포착할 수 없다.

## 네트워크 구조

- **아키텍처**: LSTM 1 layer, hidden dimension 128
- **입력**: $[q_{\text{err}}, \dot{q}] \in \mathbb{R}^2$ (관절 위치 오차, 관절 속도)
- **출력**: 예측 토크 $\hat{\tau} \in \mathbb{R}^1$
- **개수**: 12개 (하체 관절별 독립 LSTM)

## 학습 데이터

- P73 Walker 실제 보행 데이터
- 약 316,000 샘플, 1 kHz 샘플링
- 다양한 지형과 외란 조건에서 수집

## Stateful Hidden State

기존 stateless LSTM과 달리, hidden state $(h, c)$를 에피소드 내에서 유지:
- 이전 시간 스텝의 actuator 상태를 기억
- 시간에 따른 동역학 변화 (마찰 변화, 열 누적) 반영
- 에피소드 간에만 reset

## PD Warm-up Blending

에피소드 시작 시 hidden state가 초기화되어 LSTM 출력이 불안정한 문제를 해결:

$$\tau_t = (1 - \lambda(t)) \cdot \tau_{\text{PD}} + \lambda(t) \cdot \tau_{\text{LSTM}}$$

$$\lambda(t) = \frac{1}{2}(1 - \cos(\pi t / N)), \quad N = 10$$

- 처음 10 physics step (50 ms) 동안 PD → LSTM으로 cosine blending
- Blending 기간에도 LSTM은 shadow mode로 실행하여 hidden state 축적

## PACE와의 관계

| 단계 | 방법 | 역할 |
|------|------|------|
| 1단계 | PACE 방식 motor parameter ID | armature, damping, friction → 시뮬레이터 physics에 반영 |
| 2단계 | LSTM actuator network | 비선형 잔차 동역학 → actuator 레벨에서 토크 보정 |

두 단계가 결합되어 real-to-sim pipeline을 구성한다.

## 파라미터

| 파라미터 | 값 |
|---------|---|
| LSTM layers | 1 |
| Hidden dim | 128 |
| Input dim | 2 ($q_{\text{err}}, \dot{q}$) |
| Output dim | 1 ($\hat{\tau}$) |
| 관절 수 | 12 (독립) |
| Warm-up steps | 10 (50 ms) |
| 학습 데이터 | ~316k samples, 1 kHz |
