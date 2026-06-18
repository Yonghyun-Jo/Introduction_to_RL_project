# Swing Foot Clearance Tracking Penalty

> 논문 Section: Method → Reward Function Design → Gait Pattern and Swing Clearance
> 관련 코드: isaaclab_walker의 reward function

## 개념

보행 중 swing foot이 **최소 높이 궤적(minimum clearance profile)**을 따라가도록 유도하는 one-sided penalty이다. 궤적 이상이면 자유, 궤적 이하이면 penalty를 부과하여, 발 끌림(foot dragging) 없이 안정적인 swing 동작을 학습시킨다.

## Gait Phase Clock

환경의 episode step counter로부터 주기적 gait phase를 생성한다:

$$\phi = \frac{\text{step\_count} \mod T_{\text{period}}}{T_{\text{period}}} \in [0, 1)$$

여기서 $T_{\text{period}} = 40$ steps. 이 phase clock으로 biped의 contact schedule을 결정한다:

| Phase 구간 | 상태 | L발 | R발 |
|-----------|------|-----|-----|
| $[0, h)$ | Double Support (DS1) | stance | stance |
| $[h, 0.5-h)$ | Single Support (SSP1) | stance | swing |
| $[0.5-h, 0.5+h)$ | Double Support (DS2) | stance | stance |
| $[0.5+h, 1-h)$ | Single Support (SSP2) | swing | stance |
| $[1-h, 1)$ | Double Support (DS1) | stance | stance |

여기서 $h = d_{\text{ratio}}/4$, $d_{\text{ratio}} = 0.20$ (DS 비율). 본 설정에서 $h = 0.05$.

## Swing Phase의 Local Phase 변환

각 발의 swing 구간을 $[0, 1]$로 정규화한다:

$$\phi_R = \text{clamp}\left(\frac{\phi - h}{0.5 - 2h}, 0, 1\right), \quad \phi_L = \text{clamp}\left(\frac{\phi - (0.5+h)}{0.5 - 2h}, 0, 1\right)$$

## Quintic Polynomial Reference Trajectory

DWL 논문의 quintic polynomial을 사용하여 $C^2$-smooth한 bell-shaped 궤적을 생성한다:

$$z_{\text{ref}}(\phi_{\text{local}}) = \sum_{k=0}^{5} a_k \cdot (\phi_{\text{local}} \cdot T)^k, \quad T = 0.5\text{s}$$

계수: $(a_0, a_1, a_2, a_3, a_4, a_5) = (0, 0.1, 5.0, -18.8, 12.0, 9.6)$

기본 peak 높이 0.10m ($\phi_{\text{local}} = 0.5$)를 clearance_height로 스케일링:

$$z_{\text{ref}} \leftarrow z_{\text{ref}} \cdot \frac{h_{\text{clear}}}{0.10}$$

본 실험에서 $h_{\text{clear}} = 0.13\text{m}$이므로 peak = 0.13m.

profile_offset을 빼서 이륙/착지 시점 완화:

$$z_{\text{ref}} \leftarrow \max(z_{\text{ref}} - \delta_{\text{offset}},\ 0)$$

## Ground Reference (Terrain-free)

지형 높이를 query하지 않고, 접지 중인 발의 월드 z좌표를 기록하여 지면 기준으로 사용:

$$z_{\text{stance}}^i = z_{\text{foot},i}^w \quad \text{if } F_{z,i} > F_{\text{thresh}}$$

$$\text{clearance}^i = z_{\text{foot},i}^w - z_{\text{stance}}^i$$

terrain sensor 없이도 발의 지면 위 높이를 추정한다.

## One-sided Penalty

궤적 아래에 있을 때만 penalty, 위에 있으면 자유:

$$r_{\text{swing}} = -w \cdot \frac{1}{2} \sum_{i \in \{L,R\}} \max(z_{\text{ref}}^i - \text{clearance}^i,\ 0) \cdot \mathbb{1}[\text{swing}^i]$$

## Activation Gate

- 보행 명령이 있을 때 ($|v_{\text{cmd}}| > 0$) 활성화
- 정지 명령이지만 양발 정렬이 안 되었을 때 (yaw 오차 > 5도 또는 발 위치 오차 > 2cm) 활성화
- 외력(push) 감지 시 비활성화 (push_suppress_threshold = 1.0): push recovery 중 swing 궤적 강제를 풀어 자유로운 balance recovery 허용

## 핵심 설계 의도

1. **One-sided**: 궤적 이상으로 발을 더 높이 드는 것은 penalty 없음 → 장애물 회피 등 자유도 보존
2. **Quintic polynomial ($C^2$ smooth)**: 이륙/착지 시 가속도 연속 → 관절 토크 급변 방지
3. **Terrain-free ground reference**: height map/ray-cast 없이 접촉력만으로 지면 높이 추정 → sim-to-real 이식성
4. **Gait phase clock 기반**: 각 발이 언제 swing해야 하는지 명시적으로 지정 → 일정한 보행 리듬 학습

## 파라미터

| 파라미터 | 값 | 의미 |
|---------|---|------|
| $T_{\text{period}}$ | 40 steps | 보행 주기 |
| $d_{\text{ratio}}$ | 0.20 | double-support 비율 |
| $h_{\text{clear}}$ | 0.13 m | 목표 swing 최고 높이 |
| $\delta_{\text{offset}}$ | 0.0075 m | 궤적 하향 offset |
| $w$ | 80.0 | reward weight |
| $F_{\text{thresh}}$ | 5.0 N | 접지 판정 임계값 |

## 논문 반영 시 주의

- Gait Pattern Reward와 통합하여 "Gait Pattern and Swing Clearance" 하나의 subsubsection으로 구성
- Phase clock → contact schedule → swing local phase → quintic reference → one-sided penalty 순서로 서술
- 외란 시 비활성화 메커니즘은 핵심 차별점이므로 반드시 언급
