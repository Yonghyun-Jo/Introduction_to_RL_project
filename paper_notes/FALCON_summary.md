# FALCON: Learning Force-Adaptive Humanoid Loco-Manipulation — 논문 정리

> **원제**: FALCON: Learning Force-Adaptive Humanoid Loco-Manipulation
> **저자**: Yuanhang Zhang, Yifu Yuan, Prajwal Gurunath, Ishita Gupta, Shayegan Omidshafiei, Ali-akbar Agha-mohammadi, Marcell Vazquez-Chanlatte, Liam Pedersen, Tairan He, Guanya Shi (Carnegie Mellon University / Field AI / Nissan USA)
> **arXiv**: 2505.06776v2 (16 Nov 2025)
> **하드웨어**: Unitree G1 humanoid, Booster T1 humanoid
> **시뮬레이터**: Isaac Gym (NVIDIA)
> **코드**: https://github.com/LeCAR-Lab/FALCON

---

## 1. 핵심 기여 (Contributions)

1. **Dual-agent RL framework**: Whole-body control을 **lower-body (locomotion)** + **upper-body (manipulation)** 두 agent로 분해. 공유 proprioception으로 jointly 학습하되 각각 독립된 reward로 최적화.
2. **Torque-limit-aware 3D force curriculum**: End effector에 가해지는 3D 외력을 **joint torque 한계를 고려하여** progressive하게 증가시키는 학습 커리큘럼 설계.
3. **Cross-platform generalization**: Unitree G1과 Booster T1 두 플랫폼에서 **reward나 curriculum 수정 없이** 동일 학습 설정으로 정책 배포 성공.
4. Upper-body joint tracking 정확도를 기존 방법 대비 **2배 향상** (100% improvement), 동시에 강한 외력 하에서도 안정적 보행 유지.

---

## 2. 문제 정의 (Problem Setting)

### 2.1 기존 패러다임의 한계

| 패러다임 | 설명 | 한계 |
|---|---|---|
| **Lower-RL-Upper-IK** | 하체는 RL, 상체는 Inverse Kinematics (IK) | Whole-body dynamics coupling 무시, 상체 force compensation 지연 |
| **Monolithic-Whole-body-RL** | 단일 RL policy로 전신 제어 | 탐색 비효율, locomotion/manipulation 목적 간 간섭, 과적합 |

### 2.2 FALCON의 접근

- Dual-agent 구조로 상/하체 분리 학습 → 탐색 효율성 확보.
- 두 agent가 **같은 whole-body proprioception**을 공유 → 상호 행동 인식, 협조적 force adaptation 가능.
- 별도 학습이 아닌 **jointly training** → 서로의 dynamics 영향을 반영.

### 2.3 정식화

- DoF 분할: $n = n^l + n^u$ (lower-body + upper-body)
- Proprioception: $s^p_t \triangleq [q_{t-4:t}, \dot{q}_{t-4:t}, \omega^{\text{root}}_{t-4:t}, g_{t-4:t}, a_{t-5:t-1}]$ (5-step history)
  - $q_t \in \mathbb{R}^n$: joint positions
  - $\dot{q}_t \in \mathbb{R}^n$: joint velocities
  - $\omega^{\text{root}}_t \in \mathbb{R}^3$: root angular velocity
  - $g_t \in \mathbb{R}^3$: projected gravity
  - $a_{t-1} \in \mathbb{R}^n$: previous actions
- Locomotion goals: $\mathcal{G}^l_t \triangleq [v^{\text{lin,ang}}_t, \phi^{\text{stance}}_t, h^{\text{root}}_t, u^{\text{yaw}}_t]$
- Manipulation goals: $\mathcal{G}^u_t \triangleq [q^{\text{upper*}}_t]$ (AMASS dataset에서 sampled target joint angles)

---

## 3. Dual-Agent Learning Framework

### 3.1 두 Agent의 역할

| Agent | Policy | Input | Output | Reward |
|---|---|---|---|---|
| **Lower-body** | $\pi^l: s^p_t \times \mathcal{G}^l_t \mapsto \mathcal{A}^l_t$ | Whole-body proprioception + locomotion goals | Lower-body joint PD targets | Velocity tracking, height, gait |
| **Upper-body** | $\pi^u: s^p_t \times \mathcal{G}^u_t \mapsto \mathcal{A}^u_t$ | Whole-body proprioception + manipulation goals | Upper-body joint PD targets | Joint angle tracking, smoothness |

- Combined action: $a_t = [a^l_t; a^u_t]$ → joint-level PD controller.
- 각 agent는 PPO로 독립 최적화:

$$\max_{\theta_l} \mathbb{E}\left[\sum_{t=1}^T \gamma^{t-1} r^l_t\right] \quad \max_{\theta_u} \mathbb{E}\left[\sum_{t=1}^T \gamma^{t-1} r^u_t\right]$$

### 3.2 Asymmetric Actor-Critic

- Critic은 **privileged information** 추가 접근: root linear velocity, end effector 외력 $F^{ee}_t$.
- 학습 시에만 사용, deployment 시 actor만 사용.

### 3.3 M-WB-RL 대비 장점 (Training Dynamics 분석)

- **Action noise decay**: FALCON은 상/하체 모두 빠르고 smooth한 noise 감소 → 효율적 탐색.
  - M-WB-RL은 상체 action noise가 오래 지속 → 탐색 비효율.
- **Reward stability**: FALCON은 tracking error가 안정적으로 수렴.
  - M-WB-RL은 torso orientation penalty, ankle roll penalty가 심하게 fluctuate → whole-body compensation 과잉.

---

## 4. Torque-Limit-Aware 3D Force Curriculum

### 4.1 Torque-Aware Force Computation

End effector Jacobian $J_{EE} \in \mathbb{R}^{3 \times \frac{n^u}{2}}$과 joint torque limit $\tau^{\text{lim}}$, gravity compensation torque $\tau^g$를 이용하여 **각 축별 허용 가능 최대/최소 힘** 계산:

$$-\tau^{\text{lim}} \leq \tau^g + J^T_{EE} f^{ee} \leq \tau^{\text{lim}}$$

$$f^{\max}_i = \min_j \left(\frac{\tau^{\text{lim}}_j - \tau^g_j}{|J^{ji}_{EE}| + \epsilon}\right), \quad f^{\min}_i = \max_j \left(\frac{-\tau^{\text{lim}}_j - \tau^g_j}{|J^{ji}_{EE}| + \epsilon}\right)$$

### 4.2 3D Force Direction Sampling

- Dirichlet Distribution으로 $\gamma = [\gamma_x, \gamma_y, \gamma_z]$ 비율 샘플링 ($\sum \gamma_i = 1$).
- 각 축별 feasible 범위 내에서 uniform 샘플링:

$$f^{ee}_t = \sum_{i \in \{x,y,z\}} F_i \cdot e_i, \quad F_i \sim \mathcal{U}[\gamma_i \cdot f^{\min}_i, \gamma_i \cdot f^{\max}_i]$$

- 좌/우 EE의 torque 한계가 다를 수 있으므로 (비대칭 자세) 각각 독립 계산.

### 4.3 Progressive Force Scaling

- Global scaling factor $\alpha_g \in (0, 1)$이 학습 중 점진적으로 증가:

$$F^{ee}_t = \alpha_g \cdot f^{ee}_t$$

- 보행 중 planar force는 velocity 반대 방향으로 projection → force jitter 감소 (low-pass filter 적용).

### 4.4 Force Position Randomization

- EE link 위의 force application point를 wrist yaw부터 distal segment까지 **랜덤화**.
- Contact point 변화에 따른 Jacobian 변화에 robust하게 학습.

### 4.5 Torque-Limit-Aware vs Random Force 비교

| 항목 | w/o Torque-Limit-Aware | with Torque-Limit-Aware |
|---|---|---|
| Force scale $\alpha_g$ 진행 | 0.6에서 정체 (torque violation 빈번) | 1.0까지 도달 |
| Upper-body tracking (L-Force) | 0.61 | **0.36** |
| Root tracking (L-Force) | 0.54 | **0.39** |

---

## 5. Reward Function

### 5.1 Lower-body Reward (Table 5 — Appendix A.1)

**Penalty terms:**

| Term | Expression | Weight |
|---|---|---|
| Hip pos | $\|q^{\text{hip}}_{\text{roll,pitch}}\|$ | -2.5 |
| Negative knee joint | $\sum_j \mathbb{1}[q_j < q^{\min}_j]$ | -1.0 |
| Stance tap feet | $\|(p_{\text{left\_foot}} - p_{\text{right\_foot}})_x\|$ in base frame | -5.0 |
| Stance root | $\|(p_{\text{root}} - \text{mid}(p_{\text{feet}}))^y\|$ | -5.0 |
| Stand still | $\mathbb{1}[\text{no contact}]$ | -0.15 |
| Ankle roll | $\sum_j \|q^{\text{roll}}_j\|$ | -2.0 |

**Task Reward terms:**

| Term | Expression | Weight |
|---|---|---|
| Root linear velocity x | $\exp(-4.0\|v^x_t - v^{x*}_t\|_2)$ | 2 |
| Root linear velocity y | $\exp(-4.0\|v^y_t - v^{y*}_t\|_2)$ | 1.5 |
| Root angular velocity | $\exp(-4.0\|v^{\text{ang}}_t - v^{\text{ang*}}_t\|_2)$ | 4 |
| Root walk height | $\exp\left(-\frac{\|\text{command}_z - p^{\text{root}}_z\|}{0.05}\right)$ | 2 |
| Waist dofs | $\exp\left(-\frac{\sum_{\theta \in \{\text{yaw,roll,pitch}\}} (\theta^{\text{sim}} - \theta^{\text{cmd}})^2}{0.05}\right)$ | 2 |
| Upper body dofs | $\exp\left(-\frac{\|q_{\text{upper}} - q_{\text{ref}}\|^2_2}{0.01}\right)$ | 4 |

### 5.2 Upper-body Reward

- **Joint angle tracking**: Upper-body target joint angles와의 오차 최소화.
- **Smoothness / jitter 감소**: Action smoothing penalty.
- **Joint limit 준수**: Torque/position limit penalty.

---

## 6. Observation & Domain Randomization

### 6.1 Proprioception (5-step history)

| Component | Dims |
|---|---|
| Joint positions $q_{t-4:t}$ | $n \times 5$ |
| Joint velocities $\dot{q}_{t-4:t}$ | $n \times 5$ |
| Root angular velocity $\omega^{\text{root}}_{t-4:t}$ | $3 \times 5$ |
| Projected gravity $g_{t-4:t}$ | $3 \times 5$ |
| Previous actions $a_{t-5:t-1}$ | $n \times 5$ |

### 6.2 Domain Randomization (Table 6)

**Dynamics Randomization:**

| Parameter | Range |
|---|---|
| Friction | $\mathcal{U}(0.5, 1.25)$ |
| Link mass | $\mathcal{U}(0.9, 1.2) \times$ default kg |
| Base mass | $\mathcal{U}(-1.0, 3.0)$ kg |
| P Gain | $\mathcal{U}(0.9, 1.1) \times$ default |
| D Gain | $\mathcal{U}(0.9, 1.1) \times$ default |
| Control delay | $\mathcal{U}(0, 20)$ ms |

**External Perturbation:**

| Parameter | Value |
|---|---|
| Push robot | interval = 5 s, $v_{xy}$ = 1 m/s |

---

## 7. 실험 결과

### 7.1 Simulation — Loco-Manipulation Performance (Table 1)

252개 ACCAD motion targets, 3단계 force level로 평가:
- N-Force ($\alpha_g = 0$), M-Force ($\alpha_g = 0.5$), L-Force ($\alpha_g = 1.0$)

| Method | $E^{\text{upper}}_{\text{tracking}}$ (L-Force) | $E^{\text{root}}_{\text{tracking}}$ (L-Force) |
|---|---|---|
| PD-w/o-Force-Curr. | 1.44 | 1.14 |
| PID-Force-Curr. | 0.60 | 0.46 |
| M-WB-RL-with-Force-Curr. | 0.73 | 0.44 |
| **FALCON** | **0.37** | **0.45** |

- FALCON은 L-Force에서 upper-body tracking error를 **0.37**로 감소 (PID 대비 38% 개선, M-WB-RL 대비 49% 개선).
- Root velocity tracking은 M-WB-RL과 유사하게 안정적.

### 7.2 Real-World Quantitative (Table 4)

Unitree G1, 양손에 1.2 kg payload, (0.5, 0.0) m/s 보행:

| Method | $E^{\text{upper}}_{\text{tracking}}$ | $E^{\text{root}}_{\text{tracking}}$ |
|---|---|---|
| Upper-PD-Force-Curr. | 1.81 | **0.40** |
| M-WB-RL-Force-Curr. | 0.81 | 0.58 |
| **FALCON** | **0.39** | 0.42 |

### 7.3 Real-World Force-Adaptive Tasks

| Task | 플랫폼 | Force 범위 | Peak Force |
|---|---|---|---|
| **Transporting Payloads** | G1 | 0-20 N (vertical) | — |
| **Cart-Pulling** | Booster T1 + G1 + H1 | 0-100 N (longitudinal X-Y) | 107.9 N |
| **Door-Opening** | G1 | 0-40 N (multi-directional 3D) | 47.3 N |
| **Stance-Pulling** | G1 / Booster T1 | — | 57.4 N / 66.3 N |

- Whole-body compensation: 상체가 3D force에 적응, 하체가 longitudinal force에 대항하여 기울임, 수직 하중에서도 base height 안정.
- Booster T1이 G1보다 높은 peak resistive force → 낮은 CoM 덕분.

### 7.4 Autonomous Tote Logistics (Section 4.6)

- FoundationPose (6-DoF pose estimation) + MoCap 기반 글로벌 localization.
- State machine: walk → pick up tote (stance) → walk with tote → drop off (stance).
- 미지 무게의 tote를 자율적으로 운반 시연.

---

## 8. Baseline 비교 정리

### 8.1 Lower-RL-Upper-IK 변형들

| Variant | 설명 |
|---|---|
| (a) Upper-PD-w/o-Force-Curr. | PD upper-body, force curriculum 없음 |
| (b) Upper-PD | (a) + force curriculum 추가 |
| (c) Upper-PID | (b) + integral term으로 steady-state error 감소 |
| (d) Upper-PD-ID | (b) + learned force estimator + inverse dynamics torque compensation |

### 8.2 Monolithic Whole-body RL 변형들

| Variant | 설명 |
|---|---|
| (e) M-WB-RL-w/o-Force-Curr. | 단일 agent, force 없이 학습 |
| (f) M-WB-RL-with-Force-Curr. | (e) + force curriculum 추가 |

### 8.3 Upper-PD-ID (Force Estimator) 한계 (Appendix A.3)

- Force estimator로 $\hat{F}^{ee}_t$ 추정 후 $\tau = K_p(q^{\text{upper}}_t - q^{\text{upper*}}_t) + K_d \dot{q}^{\text{upper}}_t + J^T_{EE} \hat{F}^{ee}_t$로 compensation.
- **한계**: Contact point 변화 시 effective Jacobian $J'_{EE}$가 달라져 compensation 부정확.
- Quasi-static assumption → 동적 상황 (보행 중)에서 추가 오차 발생.
- **결론**: Explicit force estimation + compensation보다 FALCON의 implicit adaptation이 더 robust.

---

## 9. 우리 연구와의 비교 분석 메모

### 9.1 핵심 차이점

| 항목 | FALCON | 우리 연구 |
|---|---|---|
| 플랫폼 | Humanoid (Unitree G1, Booster T1) | Quadruped/Bipedal (locomotion) |
| Force 제어 대상 | End effector (hands) 외력 | Foot contact force (GRF) |
| Force 제어 방식 | **Implicit adaptation** (force를 명시적으로 제어하지 않고, force 하에서 tracking 유지) | Contact force estimation + direct reward |
| Force sensor | 없음 (proprioceptive implicit) | 없음 (proprioceptive estimation) |
| 구조 | Dual-agent (상/하체 분리) | Single policy |
| Force curriculum | Torque-limit-aware progressive | — |

### 9.2 참고할 기법

1. **Torque-limit-aware force computation**: Jacobian과 torque limit으로 feasible force 범위 계산 → 우리 연구에서 foot contact force의 feasible 범위 설정에 활용 가능.
2. **Progressive force curriculum**: 학습 초기엔 약한 외력, 점진적으로 증가 → contact force 제어 학습의 curriculum 설계에 참고.
3. **Dual-agent decomposition**: Locomotion과 manipulation의 reward 간섭 해소 → locomotion quality vs contact force 제어 목표 간 trade-off 관리에 영감.
4. **Implicit force adaptation**: 명시적 force estimation 없이 proprioceptive history로 force에 적응 → explicit estimation이 반드시 필요한지 재고할 근거.

### 9.3 한계점

- End effector force에만 집중, **foot contact force나 multi-contact는 미고려**.
- External torque (rotational disturbance)는 미지원 → eccentric loading, tool 조작 등에 취약.
- Force를 **tracking하는 것이 아닌 disturbance로 취급** → desired force 명령 불가 (ForceControl 논문과의 핵심 차이).
- Implicit adaptation이므로 force의 크기/방향에 대한 explicit control 불가능.

---

## 10. ForceControl 논문과의 비교

| 항목 | ForceControl (Portela et al.) | FALCON |
|---|---|---|
| Force 제어 유형 | **Explicit** (force command 추종) | **Implicit** (force를 disturbance로 보고 적응) |
| Force sensor | 없음 (proprioceptive estimation) | 없음 (proprioceptive implicit) |
| Force training | Soft contact model로 가상 외력 생성 | Torque-limit-aware curriculum으로 외력 인가 |
| Impedance control | Force policy 위 feedback loop | 지원 안 함 |
| Compliance | Zero force → compliant mode | 지원 안 함 |
| 플랫폼 | Quadruped + arm | Humanoid |
| Peak force | 90 N (whole-body pulling) | 107.9 N (cart-pulling) |

---

## 11. 주요 인용 참고문헌

- [8] Lu et al., *"Mobile-television: Predictive motion priors for humanoid whole-body control"*, arXiv:2412.07773, 2024.
- [11] Cheng et al., *"Expressive whole-body control for humanoid robots"*, arXiv:2402.16796, 2024.
- [14] Fey, Margolis, Peticco, Agrawal, *"Bridging the sim-to-real gap for athletic loco-manipulation"*, arXiv:2502.10894, 2025.
- [38] Portela et al., *"Learning force control for legged manipulation"*, ICRA 2024. ← ForceControl 논문
- [40] Mattioli & Vendittelli, *"Interaction force reconstruction for humanoid robots"*, RA-L, 2016.
- [42] Schulman et al., *"Proximal policy optimization algorithms"*, arXiv:1707.06347, 2017.
- [43] Mahmood et al., *"AMASS: Archive of motion capture as surface shapes"*, ICCV, 2019.

---

*최종 정리일: 2026-05-26*
