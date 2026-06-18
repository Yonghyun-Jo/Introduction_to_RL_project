# Virtual Spring Reward

> 논문 Section: Method → Contact Force Estimation 기반 보상 설계 → Virtual Spring Reward
> 관련 코드: isaaclab_walker의 reward function

## 개념

접지 순간의 충격력을 줄이기 위해, 각 발에 **가상 스프링(virtual spring)**을 부착한 것처럼 동작하도록 유도하는 reward term이다. 로봇의 다리 관절은 rigid body이지만, 이 reward를 통해 policy가 마치 발과 base(골반) 사이에 스프링이 있는 것처럼 compliant한 착지 동작을 학습하게 된다.

## 수식 구조

### 1. 기준 위치 캡처

각 발이 swing → stance로 전환되는 순간(first contact), base_link 기준 발의 상대 z좌표를 캡처한다:

$$z_d^i = z_{\text{foot},i} - z_{\text{base}} \quad \text{at first contact}$$

### 2. 기준 힘(baseline force)

접촉 중인 발 개수 $n_c$에 따라 명목 지지력을 계산한다:

$$F_{z,0} = \frac{\alpha \cdot m \cdot g}{n_c}$$

- $\alpha$: baseline margin (**0.7**)
- $m$: 로봇 질량 (**60.3 kg**)
- $\alpha < 1.0$이면 정상 보행의 지면 반력보다 낮은 기준점을 설정하여, 보행 중에도 약간의 compliance를 유도

### 3. 스프링 목표 위치

현재 접촉력과 기준력의 차이에 비례하여 목표 위치가 이동한다:

$$z_{\text{target}}^i = z_d^i + \frac{F_{z,i} - F_{z,0}}{K}$$

- $K$: 가상 스프링 강성 (**9000 N/m**)
- $F_{z,i} > F_{z,0}$: 충격 하중 → 목표가 위로(base에 가까이) → 무릎 굽힘 유도 (충격 흡수)
- $F_{z,i} < F_{z,0}$: push-off → 목표가 아래로 → 다리 펴기 허용

### 4. 비용 함수

실제 상대 위치와 목표 위치의 L2 오차:

$$r_{\text{spring}} = -w \cdot \frac{1}{2} \sum_{i \in \{L,R\}} (z_i - z_{\text{target}}^i)^2 \cdot \mathbb{1}[\text{contact}_i]$$

- $w$: reward weight (**8.0**)
- 접촉 중인 발에만 적용 (swing leg에는 미적용)

## 핵심 설계 의도

1. **Rigid body 로봇에 virtual compliance 부여**: 실제 스프링 없이도 policy가 착지 시 무릎을 능동적으로 굽혀 충격을 흡수하는 동작을 학습
2. **양방향(bidirectional) 동작**: 충격 흡수뿐 아니라 push-off 시 다리 extension도 자연스럽게 허용
3. **$\alpha$ (baseline_margin)로 sensitivity 조절**: $\alpha = 0.7$이면 $F_{z,0} = 414\text{N}$ (single support 기준). 정상 보행 peak ~500N에서 약 1cm의 미세한 compliance만 요구하여, swing foot trajectory 추종과의 충돌을 최소화
4. **$K$ (spring stiffness)로 compliance 강도 조절**: K가 클수록 stiff (작은 위치 변화), 작을수록 soft (큰 위치 변화)

## 물리적 비유

이 reward는 실제 로봇 다리에 **직렬 탄성 액추에이터(SEA)**를 장착한 것과 유사한 효과를 RL policy를 통해 구현한다. SEA가 기계적으로 충격을 흡수하듯, 이 reward는 policy가 관절 궤적을 조절하여 등가의 충격 흡수 동작을 생성하도록 유도한다.

## 기존 방식과의 차이

| 방식 | 접근 | 한계 |
|------|------|------|
| Foot velocity tracking (DWL) | 착지 속도를 줄이는 궤적 추종 | 계획된 착지만 유효, 외란 미대응 |
| Force magnitude penalty (QuietWalk) | $r = -\alpha \cdot f_z^2$ | Stance phase 정상 하중도 penalize |
| **Virtual spring (Ours)** | 접촉력 기반 목표 위치 추종 | 충격 시에만 reactive, 양방향 |

## 파라미터

| 파라미터 | 값 | 의미 |
|---------|---|------|
| $K$ | 9000 N/m | 가상 스프링 강성 |
| $\alpha$ | 0.7 | baseline force margin ($F_{z,0}$ = 414N @SS) |
| $w$ | 8.0 | reward weight |
| $m$ | 60.3 kg | 로봇 질량 |

## 논문 반영 시 주의

- Introduction에서는 수식 없이 "가상 스프링 보상을 통해 접촉력에 비례한 compliant 착지 동작을 유도한다" 정도로 서술 [B4]
- Method에서 4단계 수식 전개
- Experiments에서 ablation (virtual spring 유무 비교)
