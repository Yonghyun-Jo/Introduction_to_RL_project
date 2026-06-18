# 논문 작성 규칙

> **참고 논문**: FACET (CoRL 2025), DWL (arXiv 2024), WMR (arXiv 2025)
> **대상 학회**: JKROS (Journal of Korea Robotics Society)
> **현재 단계**: 한글 초안 → 최종 영어 변환 예정

## 작성 전략
- **1단계 (현재)**: 한글/영어 혼용으로 초안 작성 (내용 우선, 표현 나중)
- **2단계**: 전체 영어로 변환
- **3단계**: 최종 교정 및 KROS 포맷 맞춤

---

## A. 인칭/주어

- **[A1]** 영어 서술 시 "We" 사용 — "We propose...", "We validate...", "Our method..."
  - 근거: FACET/DWL/WMR 3편 모두 "We" 사용
- **[A2]** 한글 서술 시 "본 연구는", "본 논문에서는" 사용 (현재 초안 단계)
  - 영어 변환 시 A1로 자동 전환

## B. Introduction 구조

- **[B1]** 구조: 분야 큰 그림 (2-3문장) → 기존 한계 → 제안 → 기여 목록
  - 근거: FACET (RL 성과→force 무시 한계→FACET 제안→기여 2개), WMR (휴머노이드 잠재력→센서 한계→WMR 제안→기여 3개), DWL 동일 패턴
- **[B2]** 기여 목록은 numbered list 사용 — `\begin{enumerate}`
  - 근거: DWL numbered 3개, WMR numbered 3개, FACET bullet 2개
- **[B3]** 기여 목록에 정량 결과 포함 가능 — "achieving 80% reduction in..."
  - 근거: FACET "80% reduction in collision impulse", DWL "world's first humanoid robot to master..."
  - 단, 실험 결과가 확정된 후에만 추가
- **[B4]** Introduction에서 수식 사용 금지
  - Intro는 연구 동기와 기여를 서술하는 섹션이므로 수식 없이 텍스트로만 설명
  - 수식이 필요한 내용은 Method 섹션 이후에서 다룬다

## C. Related Work 구조

- **[C2]** `\subsection{}`으로 주제별 구분
  - 근거: DWL IEEE 스타일 subsection 사용
  - 현재 논문: Parallel Mechanism / RL Locomotion / Actuator Modeling / Contact Force Control 4개 subsection
- **[C3]** 각 paragraph 끝에 "우리와의 차이" 1-2문장
  - "However, ...", "In contrast, our method...", "본 연구는 ... 이 한계를 극복한다."
  - 근거: FACET "However, it requires explicitly switching...", WMR "However, these methods do not avoid passing the gradient...", DWL 동일 — **3편 모두**

## D. Observation/Action Space 서술

- **[D1]** Observation은 Table로 정리 + 본문에서 간단히 설명
  - 근거: DWL TABLE I, WMR TABLE I — Components/Dims/Observation/State 열
- **[D2]** 본문에서 inline 수식으로도 핵심 구성 나열 — `$o_t = (\omega, q, \dot{q}, g, a_{t-1})$`
  - 근거: FACET inline 수식 사용
  - D1 Table과 D2 inline 병행 가능
- **[D3]** Action은 1-2문장으로 간결하게
  - "Each action $a_t \in \mathbb{R}^{12}$ determines target positions, tracked by a PD controller."
  - 근거: FACET 1문장, DWL 1문장, WMR 2문장 — **3편 모두 간결**

## E. 수식 서술

- **[E0]** 수식에 숫자를 직접 넣지 않는다 — 기호(symbol)로 표기하고 값은 Table에
  - ❌ `$\mathcal{L} = \mathcal{L}_{\text{PPO}} + 5.0 \cdot \mathcal{L}_v$`
  - ✅ `$\mathcal{L} = \mathcal{L}_{\text{PPO}} + \lambda_v \mathcal{L}_v$` (값은 Table에)
  - 근거: DWL `L_DWL = L_denoise + λ_π L_π + λ_v L_v` (기호), FACET `K_p, K_d, m` (기호) — 본문 수식에 숫자를 넣는 논문 0편

- **[E0-1]** 수식 뒤에 weight/hyperparameter 값을 inline으로 나열하지 않는다
  - ❌ "여기서 $\sigma = 0.5$, $w_{xy} = 3.5$이다."
  - ✅ 수식 뒤 "여기서" 설명은 **변수의 의미**만 서술 (값은 Table에)
  - KROS는 Appendix가 없으므로 본문 내 테이블로 대체

- **[E1]** 수식 직후 반드시 변수 설명 — "where $m$ is the virtual mass, $K_p$ is the stiffness..."
  - 모든 기호는 **첫 등장 시** 반드시 정의 (정의 없이 등장하는 기호 금지)
  - 근거: FACET Eq(1), DWL Eq(2), WMR Eq(1) — **3편 모두 동일 패턴**

- **[E1-1]** 벡터는 수식으로 먼저 정의하고, 아래에서 각 성분을 $\in \mathbb{R}^n$으로 설명
  - ❌ "각속도 (3D), 중력 (3D), 관절 위치 (12D)" — 비공식 표기
  - ✅ `$o_t = [\omega_t, g_t, q_t, ...]$` 수식 후 "여기서 $\omega_t \in \mathbb{R}^3$은 ..."
  - 근거: DWL Table I + inline 수식 병행, FACET inline `$u = (x, K_p, K_d, m)$`

- **[E2]** Loss 수식은 전체를 한 번에 보여주고 각 항 설명
  - 근거: DWL `L_DWL = L_denoise + λ_π L_π + λ_v L_v`, WMR 동일 패턴
- **[E3]** Reward 수식은 개별 항목마다 독립 equation
  - 근거: DWL/FACET 각각 별도 수식

## F. Experiments 구조

- **[F1]** Research Question으로 시작 — "We evaluate: Q1: ..., Q2: ..."
  - 근거: FACET "Q1: Must we use integrated...", WMR "How does the gradient cutoff affect..?"
- **[F2]** Baseline 목록을 먼저 정의 → 각 실험 서술
  - 근거: DWL 3개 baseline 먼저 정의 (DWL/PPO/DWL_p), WMR 5개 baseline 먼저 정의
- **[F3]** Bold 소제목으로 실험 구분 — `\textbf{Robustness to large perturbations.}` 본문 계속
  - 근거: FACET bold heading per experiment — 간결하고 읽기 좋음
- **[F4]** Simulation 실험 → Real-world 실험 순서
  - 근거: FACET "5. Simulation" → "7. Real-World", DWL/WMR 동일 — **3편 모두**

## G. Figure/Table 캡션

- **[G1]** Figure 캡션에 결과 해석 포함 가능 — "FACET achieves superior robustness..."
  - 근거: FACET Fig.4 캡션에 비교 결과 해석 포함
- **[G2]** 데이터 Figure는 사실 서술 — "Comparison of ground truth and reconstruction."
  - 근거: WMR Fig.5 사실만 기술
  - G1과 G2를 Figure 성격에 따라 혼용: 비교 Figure → G1, 데이터 시각화 → G2
- **[G3]** Table 캡션은 짧게 (1줄) + 상세 설명은 본문에서
  - 근거: DWL TABLE I "Summary of Observation Space." (1줄), FACET Table 1 (1줄)

## H. 용어 통일

- **[H1]** 약어 첫 등장 시 풀어쓰기 — "reinforcement learning (RL)" 이후 "RL"만
  - 근거: FACET/DWL/WMR **3편 모두 동일**
  - 적용 대상: RL, PPO, POMDP, DR, LSTM, MLP, GRU, PD, CoM, GRF, SEA 등
- **[H2]** "sim-to-real" (하이픈 포함, 소문자)
  - 근거: DWL/WMR/FACET **3편 모두 이 형태**
  - ❌ sim2real, Sim-to-Real, sim to real
- **[H3]** "domain randomization" (소문자) — 첫 등장: "domain randomization (DR)"
  - 근거: DWL "domain randomization (DR) methods", WMR "domain randomization (DR)"
- **[H4]** "PD controller" (대문자 PD)
  - 근거: DWL/FACET/WMR **3편 동일**
- **[H5]** "Proximal Policy Optimization (PPO)" → 이후 "PPO"
  - 근거: DWL/WMR **동일**
- **[H6]** 한글 본문에서 기술 용어는 영어 유지 — 번역하지 않음
  - ✅ "sim-to-real transfer를 달성한다", "domain randomization 범위를 줄인다"
  - ❌ "시뮬-실제 전이", "영역 무작위화"
  - 한글화할 용어: 강화학습, 보행, 보상, 관절, 토크, 접촉력, 외란 등 일반 역학 용어
  - 영어 유지할 용어: sim-to-real, domain randomization, PD controller, actuator network, encoder, decoder, latent, PPO, LSTM, MLP, teacher-student, privileged information 등 RL/ML 전문 용어

## H-2. 문장 전환 규칙

- **[H7]** 문단/문장을 "그러나", "하지만"으로 시작하지 않는다
  - ❌ "그러나 이러한 방법은 X의 한계를 가진다."
  - ✅ "이러한 방법은 X에 효과적이나, Y의 한계를 가진다."
  - 패턴: 장점 인정 → 한계 지적을 **한 문장 안에서** 수행
  - 참고 패턴 (영어):
    - "While effective in X, these methods struggle to Y"
    - "Despite these advances, most existing methods still rely on..."
    - "Although X, they do not directly Y"
  - 근거: FACET "While effective in controlled settings, these methods struggle to generalize...", DWL "However" 문장 중간 삽입, WMR "Despite these advances, ..." — 3편 모두 문단 첫 단어로 "However" 사용하지 않음

- **[H8]** 기존 방법론의 한계를 서술할 때, 방법론 소개 → 한계 지적 순서로 작성
  - 새 문단은 "이를 해결하기 위해 X가 제안되었다"로 시작
  - 같은 문단 내에서 "이러한 접근들은 X에 효과적이나, Y는 다루어지지 않았다"로 전환
  - ❌ 별도 문단에서 "그러나 이들은 한계가 있다"
  - ✅ 같은 문단 내에서 장점 → 한계 → 우리와의 차이를 자연스럽게 연결

## H-3. Introduction 서술 규칙

- **[H9]** Topic narrowing: 넓은 주제 → 좁은 주제 → 세부 주제로 점진적으로 좁힌다
  - 1문단: 가장 넓은 주제 (예: 휴머노이드 로봇 → 이족 보행)
  - 2문단: 좁은 주제 (예: RL 기반 보행 발전 → 미해결 문제)
  - 3문단: 세부 주제 (예: 기존 방법론 → 한계)
  - 각 전환이 급하지 않게, 한 문단 안에서 하나의 topic transition만
  - ❌ 한 문단에서 "휴머노이드 → 이족 보행 → 충격력 → 순응적 접촉 필수" (3단 점프)
  - ✅ 1문단: "휴머노이드 → 이족 보행 핵심", 2문단: "RL 성과 → 충격력 미고려"

- **[H10]** Contribution 제목은 **목적 + 수단** 형태로 작성
  - ❌ "Contact force estimation 및 virtual spring reward" (수단만)
  - ✅ "이족 보행 시 순응적 접촉 생성을 위한 접촉력 추정 및 가상 스프링 보상" (목적 + 수단)
  - 근거: DWL "A controllable and adaptive framework **for learning humanoid locomotion**..."

- **[H11]** Contribution 2개 이상일 때, 앞 문단에서 각 contribution의 동기(왜 필요한지)를 미리 제시
  - ❌ 접촉력 얘기만 하다가 갑자기 "actuator modeling도 기여" (점프)
  - ✅ "접촉력 정책을 sim에서 학습하려면 actuator가 정확해야 한다" (다리 문장 삽입)

- **[H12]** 특정 논문(DWL 등)의 상세 설명은 Introduction에 넣지 않고 Related Work에서
  - Introduction에서는 인용만 (`\cite{}`), 방법론 상세(encoder-decoder 등)는 Related Work

- **[H13]** 논문 구성 안내 (마지막 문단)는 실제 section 구조와 반드시 일치시킨다

## H-4. Method 서술 규칙

- **[H14]** subsubsection (4.1.1) 레벨을 최소화한다 — subsection (3.1)까지만 사용
  - 근거: DWL/FACET 모두 subsubsection 사용 안 함
  - 개념적으로 구분이 필요하면 `\paragraph{}` 또는 `\textbf{}` 사용

- **[H15]** 네트워크 아키텍처 차원(MLP [256, 256, 256], (470D) 등)은 본문에 넣지 않는다
  - Figure에 표기하고 본문에서는 `\figref{fig:network}` 참조
  - 근거: DWL "network architecture details can be found in Appendix Table", FACET 동일

- **[H16]** 구현 디테일(LUT, BEMF clipping, cosine blending step 수 등)은 본문에 넣지 않는다
  - 재현에 필요한 세부사항은 Table 또는 코드 공개로 대체
  - 본문에는 **무엇을 왜 하는지**만 서술

- **[H17]** bib 엔트리에 "submitted to", "under review" 등 출판 상태를 넣지 않는다
  - ❌ `note={Submitted to IJRR}`
  - ✅ `journal={arXiv preprint arXiv:XXXX.XXXXX}` 또는 출판된 venue만

## I. Conclusion 구조

- **[I1]** 구조: 방법 요약 → 핵심 결과 요약 → Future work
  - 근거: DWL (방법→결과→"visual information will be added"), WMR (방법→결과→"integrate terrain perception") — **3편 동일**

## J. 언어/포맷 규칙

- **[J1]** 본문은 한글, 기술 용어는 영어 유지 (현재 초안 단계, 추후 전체 영어 변환)
  - "강화학습(RL)을 사용하여 sim-to-real transfer를 달성한다."
- **[J3]** Section 제목은 영어 — "1. Introduction", "2. Related Work", "3. System Overview"
- **[J4]** Figure/Table 캡션은 영어 (KROS 규정)

---

## 용어 통일 참조표

| 용어 | 한글 본문 | 영어 변환 후 |
|------|----------|------------|
| 강화학습 | 강화학습(RL) → RL | reinforcement learning (RL) → RL |
| 보상 | 보상 | reward |
| 관절 | 관절 | joint |
| 토크 | 토크 | torque |
| 접촉력 | 접촉력 | contact force |
| 지면 반력 | 지면 반력 | ground reaction force (GRF) |
| 외란 | 외란 | perturbation / disturbance |
| 보행 | 보행 | locomotion / walking |
| 착지 | 착지 | touchdown / footfall |
| sim-to-real | sim-to-real | sim-to-real |
| domain randomization | domain randomization (DR) | domain randomization (DR) |
| actuator network | actuator network | actuator network |
| PD controller | PD controller | PD controller |
| PPO | PPO | Proximal Policy Optimization (PPO) |
| teacher-student | teacher-student | teacher-student |
| privileged information | privileged 정보 | privileged information |
| latent | latent | latent representation |
| encoder/decoder | encoder/decoder | encoder/decoder |
| LSTM/MLP/GRU | LSTM/MLP/GRU | LSTM/MLP/GRU |
| contact momentum | contact momentum | contact momentum |
| virtual spring | virtual spring | virtual spring |

---

## daily_review.py 반영 사항

terminology 검사에서 다음은 **혼용 허용** (에러로 잡지 않음):
- "강화학습" + "RL" → 한글 본문에서 자연스러운 혼용
- "humanoid" + "휴머노이드" → 한글 본문 vs 영어 캡션에서 각각 사용

terminology 검사에서 다음은 **에러로 잡아야 함**:
- "sim2real", "Sim-to-Real", "sim to real" → "sim-to-real"로 통일
- "actuator net" → "actuator network"로 통일
- "domain Randomization" (대문자 R) → "domain randomization"으로 통일
