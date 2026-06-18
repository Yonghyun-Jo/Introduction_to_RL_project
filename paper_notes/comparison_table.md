# 관련 논문 비교 분석 — 논문 스토리라인 기준

> 논문의 두 축에 따라 각각의 비교 대상을 정리
> - **축 1 (기여 1)**: Contact force 제어 방식 → DWL과 비교
> - **축 2 (기여 2)**: Real-to-Sim actuator modeling → PACE와 비교

---

## 논문 스토리라인 요약

### 1장: Contact Force Estimation + Virtual Spring Reward
- P73 Walker (~60 kg) → 무거운 bipedal 로봇에서 contact force peak는 치명적
- **DWL 방식의 한계**: quintic spline으로 착지 속도를 줄이는 건 "계획된 착지"만 부드럽게 함
- **우리 방식**: contact force를 직접 추정 → virtual spring reward → **의도치 않은 외력(push 등)에도 peak 억제**
- DWL 네트워크 구조(encoder-decoder)를 참고하되, contact force estimation을 추가

### 2장: Real-to-Sim Approach
- **2-1**: PACE 논문 방식으로 motor parameter identification → 학습 환경 반영
- **2-2**: LSTM actuator network으로 sim-to-real gap 추가 축소

---

## 축 1: Contact Force 제어 — DWL vs Ours

> **비교 목적**: DWL의 "foot velocity tracking으로 간접 제어" vs 우리의 "contact force 직접 추정 + virtual spring"

### 1.1 접근법의 근본적 차이

| 항목 | DWL (Gu et al., 2024) | **Ours** |
|---|---|---|
| **Contact force 제어 철학** | 간접 — foot velocity proxy | **직접 — contact force estimation** |
| **착지 시** | Quintic spline으로 착지 속도 감소 → force 자연 감소 | Contact force 추정 → virtual spring으로 보상 |
| **외란 (push 등) 시** | 대응 메커니즘 없음 (spline은 사전 계획) | **Contact force peak 억제** (추정값 기반 실시간 대응) |
| **논문 근거** | "foot velocity tracking promotes gentle ground contacts" (IV-B-1) | $\boldsymbol{\tau} = \mathbf{J}^T(q)\mathbf{F}$ → force 감소 = torque 감소 = 하드웨어 보호 |

### 1.2 DWL의 Contact Force 관련 한계

1. **Quintic spline은 "계획된 보행"에만 유효**
   - Swing phase에 사전 정의된 궤적 $f(t) = \sum a_k t^k$ 추종
   - 외란으로 인한 예상치 못한 접촉에는 대응 불가
   
2. **Direct contact reward가 사실상 없음**
   - `Large contact` penalty: 400 N 초과 시에만, weight -0.01 (전체 reward 중 최소)
   - Stance phase의 `Periodic Force` reward: contact force를 "유지"시키는 방향 (줄이는 방향이 아님)

3. **무거운 로봇에서의 문제**
   - DWL 대상: XBot-S (38 kg) — 상대적으로 가벼움
   - P73 Walker (~60 kg) — 동일 속도에서 impact force가 질량에 비례하여 증가
   - Velocity proxy만으로는 질량 증가에 따른 force scaling을 보상할 수 없음

### 1.3 우리 방식의 장점

| 시나리오 | DWL (velocity proxy) | **Ours (force estimation + virtual spring)** |
|---|---|---|
| **정상 보행 착지** | Spline으로 soft landing → force 감소 | Force estimation으로 soft landing + force feedback |
| **측면 push 후 복귀** | Spline이 push를 고려하지 않음 → force peak | **Force 추정 → spring이 peak 억제** |
| **불균형 지면 착지** | Spline은 flat terrain 기준 설계 | Force feedback이 지형에 adaptive |
| **연속 외란** | 매 cycle마다 동일 spline → 누적 진동 가능 | Force 기반 실시간 댐핑 |

### 1.4 네트워크 구조 비교

| 항목 | DWL | **Ours** |
|---|---|---|
| **참고/활용 관계** | — | DWL 구조 참고하여 발전 |
| **Encoder** | GRU(47→256) + MLP→24D latent | MLP history(470→512→256→64D latent) |
| **Decoder/Supervision** | Decoder: 24D→64→184D (full state reconstruction) | **3-head supervision**: vel(3D) + **foot force(6D)** + future(30D) |
| **Contact force 정보** | Decoder가 contact mask(2D binary) 복원 | **Critic obs에 foot force 6D 포함** (Fx/Fy/Fz × 2 feet) |
| **Actor input** | Latent 24D만 | History-stacked 470D (47×10) |
| **핵심 차이** | Contact는 binary mask → force magnitude 없음 | **Force magnitude 추정 → reward에 반영** |

---

## 축 2: Real-to-Sim Actuator Modeling — PACE vs Ours

> **비교 목적**: PACE의 "parametric ID" vs 우리의 "PACE ID + LSTM actuator net" 하이브리드

### 2.1 Motor Parameter Identification (PACE 방식 차용)

| 항목 | PACE | **Ours** |
|---|---|---|
| **방법론** | CMA-ES로 {$I_a, d, \tau_f, \tilde{q}_b, T_d$} 식별 | **동일 방법론 적용** |
| **식별 대상** | $4n+1$ parameters (n=joint 수) | Per-joint: armature, viscous/Coulomb friction |
| **데이터** | ~20s in-air chirp | Real walking data에서 추출 |
| **적용** | Isaac Gym에 직접 반영 | **IsaacLab에 반영** (per-joint friction, armature 설정) |

### 2.2 LSTM Actuator Network (PACE를 넘어서)

| 항목 | PACE (parametric only) | **Ours (parametric + LSTM)** |
|---|---|---|
| **Actuator 모델** | Linear: $I_a\ddot{q} + d\dot{q} = \tau$ | **Per-joint LSTM** (128 hidden, 1 layer) |
| **비선형 동역학** | 포착 불가 (linear assumption) | **포착 가능** (LSTM이 implicit하게 학습) |
| **학습 데이터** | ~20s encoder-only | Real walking data (P73 on rough terrain) |
| **Torque sensor** | 불필요 | 불필요 (input: pos_err, vel → output: torque) |
| **4-bar linkage** | 미지원 | **Angle-dependent torque limit LUT** (knee, ankle) |
| **BEMF clipping** | PD saturation | **Per-joint peak/stall torque + velocity limit** |
| **Hidden state** | N/A | **Stateful** (h,c 유지, episode 간 reset) |
| **PD warm-up** | N/A | **10 steps cosine blend** (PD→LSTM, 50ms) |

### 2.3 왜 PACE만으로 부족한가 (P73 Walker 맥락)

1. **비선형 actuator dynamics**: P73의 감속기, 4-bar linkage, BEMF 특성은 linear $I_a\ddot{q} + d\dot{q} = \tau$로 표현 불가
2. **AnklePitch 토크 포화 32-35%**: 실측 데이터에서 관찰된 높은 포화율은 parametric 모델의 한계 시사
3. **좌우 비대칭**: HipYaw 등에서 L/R 2.4× 차이 → per-joint LSTM이 개별 특성 포착

### 2.4 하이브리드 접근의 장점

```
[PACE 방식]                    [추가: LSTM Actuator Net]
Motor parameter ID         →   Per-joint LSTM 학습
(armature, friction, etc.)     (실제 보행 데이터 기반)
        ↓                              ↓
Isaac Sim physics에 반영       Actuator 레벨에서 torque 보정
        ↓                              ↓
        └──────── 학습 환경 ────────────┘
                    ↓
            Policy training (PPOFuture)
                    ↓
            Zero-shot sim-to-real deploy
```

---

## 종합: 논문 Section별 활용 가이드

| 논문 Section | 비교 대상 | 핵심 주장 |
|---|---|---|
| **1. Introduction** | DWL, PACE (both) | 기존 방식들은 contact force를 간접적으로만 제어 + actuator dynamics를 DR로 커버 |
| **2. Related Work** | DWL (contact 관련) | Velocity tracking proxy의 한계 → 외란 시 contact peak 미대응 |
| **2. Related Work** | PACE (sim2real 관련) | Parametric ID의 한계 → 비선형 dynamics 포착 불가 |
| **4. Method - 4.1~4.3** | DWL | DWL 네트워크 참고 + contact force estimation 추가 |
| **4. Method - 4.4** | PACE | PACE 방식 motor parameter ID + LSTM actuator net |
| **5. Experiments** | DWL | 동일 외란 조건에서 contact force peak 비교 |
| **5. Experiments** | PACE | Actuator fidelity 비교 (parametric vs LSTM) |

---

*최종 정리일: 2026-05-11*
