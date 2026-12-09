# StockView-ppo

**PPO 강화학습으로 한국 주식 포트폴리오를 운용하는 에이전트** — 강화학습개론(2026-2) 프로젝트 공개용 저장소

매 20거래일마다 후보 약 200종목 중 5종목과 비중을 정하는 PPO 에이전트를 만들고, **KODEX 200을 그냥 들고 있는 것(바닥선)을 넘을 수 있는가**를 실제 매매 규칙(1주 단위, 수수료·세금·슬리피지, 손절)을 재현한 시뮬레이터에서 시험했다.
약 160개 학습 run(11세대 + 단일 요인 실험 + 걷기식 검증)을 거치며 설계 → 실패 → 진단 → 개선을 반복한 기록이다.

- 제출 자료: [docs/StockView_PPO_강화학습_프로젝트.pptx](docs/StockView_PPO_강화학습_프로젝트.pptx)
- 설계서(2026-11-24, r7 기준): [docs/StockView_RL_design_2026-11-24.pdf](docs/StockView_RL_design_2026-11-24.pdf)

> 투자 권유가 아니다. 최종 시험 구간(2025-01 이후)은 사전 등록 전이라 아직 쓰지 않았고, 아래 숫자는 모두 학습·검증 구간(2010~2024) 결과다.

---

## 1. 문제 정의 (MDP)

| 요소 | 정의 (현재 설계 r11) |
|---|---|
| **결정 시점** | t일 장 마감 뒤 결정 → t+1일 집행(시가 매도, 하루 평균가 매수). 한 스텝 = 20거래일, 사이 19일은 비중 유지·손절만 |
| **상태 s** | 종목별 X(특성 23개를 후보 안 0~1 순위로 + 1주 가격/평가액 + 거래대금 여유 + 결측 표시 = 26) · 종목별 H(보유 비중·보유일수·손익·고점 대비·쿨다운) · 계좌 G(10) · 시장 M(17: 국내·미국 지수, VIX, 금리, 환율 — 미국은 t−1일까지) |
| **행동 a** | ① 종목 5개를 Plackett–Luce로 순서대로 선택 ② 5종목 + KODEX 200 + 단기채 + 현금 8칸 비중을 Dirichlet로. 매수/매도/보유는 환경이 "목표 비중 − 현재 비중"으로 변환 |
| **제약** | 시작점 KODEX 200 약 90%(아무것도 안 함 = 보상 0), 종목 합 ≤ 50%, 단기채+현금 ≤ 5%, 종목 ≤ 15%, 업종 ≤ 35%, 살 수 없는 종목은 마스킹 |
| **보상 r** | 하루 `log(1+R_계좌) − log(1+R_KODEX200)` − 0.1 × (KODEX보다 못한 폭) − 0.01 × (안전 상한 초과 몫), 20일 합 |
| **에피소드** | 252거래일, 시작일·시작 금액(100만·300만·500만 원) 무작위, 시간 제한 끝은 V(s_T)로 이어 붙임 |

## 2. PPO 설정

| 항목 | 값 |
|---|---|
| 정책 신경망 | 종목 인코더(MLP 64) → 종목 간 Attention(4 heads) → 종목 점수·비중 / 시장·계좌 문맥은 ETF·채권·현금 비중과 가치에만 |
| 롤아웃 | 환경 8개 × 결정 128회 = 1,024결정 / 갱신 |
| 우위 | GAE, γ = 0.99²⁰(결정당), λ = 0.9, 우위 정규화 |
| 갱신 | clip ε = 0.2, 미니배치 256 × 최대 10 epoch, 가치 0.5 · 엔트로피 0.005, 기울기 노름 0.5, KL > 1.5×0.03이면 중단 |
| 선택 | 10갱신마다 검증 2구간(2019-20, 2023-24) × 시작 금액 3종, 낮은 구간 점수 3회 평균으로 best |

## 3. 주요 결과 (검증 구간, KODEX 200 대비 연 초과수익)

| 발견 | 근거 |
|---|---|
| 학습은 되는데 일반화가 안 됐다 (r2~r7) | 학습 에피소드 초과는 run의 94%에서 양수, 검증 최고점은 학습 업데이트 중앙 500회(전체의 13%) |
| 결정 주기 20일 > 5일 | 학습 끝 검증 −7.0%(10시드) vs −13.6%(26시드), 차이 +6.6%p (95% CI +4.3~+8.9) |
| 행동 공간이 보상 기준과 안 맞았다 | KODEX ≤ 30% 제약으로 '보상 0인 행동'이 없었음 → KODEX 코어 + 기울이기(r8~)로 재설계 |
| r11(잠정): 처음으로 종목을 담으면서 KODEX를 넘음 | 5시드 평균 2019-20 +7.0%p, 2023-24 +6.6%p — 단 95% CI가 0을 포함(−2.4~+16.4, −0.1~+13.3) → 걷기식으로 재확인 중 |

## 4. 저장소 구조

```
rl/
  env/        시뮬레이터: 체결·비용(costs.py), 방패·보상(portfolio.py)
  agent/      관측(obs.py), 신경망·행동 분포(net.py), PPO 학습(ppo.py), 야간 학습 일정(nightly.py)
  shield/     종목·업종 상한(caps.py), 낙폭 사다리(ladder.py), 손절(stops.py)
  data/       특성·패널 생성(features.py, panel.py), DART 공시·재무·주식 수
  research/   검증 도구: 성장 판정, 걷기식 수익 요인, 기울이기 분해, 학습 곡선, PBO/DSR(verify/)
  strategy/   규칙 기반 기준선
  configs/    모든 파라미터(base.yaml), 비용(costs.yaml), 자산·업종
  tests/      단위 테스트 182개 (미래 정보 차단, 환경 규칙, 학습 루프)
  demo.py     데이터 없이 전체 흐름을 돌려 보는 데모
```

## 5. 실행 방법

Python 3.10 이상. 아래 1~3단계는 **데이터 없이** 동작한다(CPU로 충분).

### 1) 설치

Windows (PowerShell)
```powershell
git clone https://github.com/yuhwani/StockView-ppo.git
cd StockView-ppo
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux
```bash
git clone https://github.com/yuhwani/StockView-ppo.git
cd StockView-ppo
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

이후 명령의 `python`은 Windows면 `.\venv\Scripts\python.exe`, macOS/Linux면 `venv/bin/python`이다.

### 2) 데모 — 학습 → 평가 전체 흐름 (약 10~30초)

```bash
python -m rl.demo                # r11 설정(KODEX 200 코어 + 기울이기)
python -m rl.demo --updates 20   # 더 길게
python -m rl.demo --simple       # 제약 없는 기본 설정
```

가상 종목 12개로 만든 합성 시장에서 실제 학습 코드(`rl.agent.ppo`)를 그대로 돌린다:
관측 생성 → 행동 샘플(Plackett–Luce + Dirichlet) → 환경(체결·비용·방패) → 보상 → GAE → PPO 클립 갱신 → 검증 평가.
끝나면 갱신마다 학습 에피소드 초과·가치 손실·KL·종목 비중·검증 초과 표를 출력하고, 체크포인트(`best.pt`, `last.pt`, `log.jsonl`)를 임시 폴더에 남긴다.
가상 시장이라 수익 숫자에는 의미가 없다.

출력 예시:
```
갱신   학습 에피소드 초과   가치 손실       KL   종목 비중   검증 초과(KODEX 대비)
   1           +1.13%     0.401  -0.0010      4.3%                    -
   2           -0.25%     0.239   0.0106      4.8%               +0.84%
   ...
```

### 3) 테스트 (182개)

```bash
python -m pytest rl/tests -q
```

미래 정보 차단(공시는 다음 날부터, 라벨은 에피소드 안에서만), 체결·비용·손절 규칙, 행동 분포의 로그확률, 학습 루프, 검증 통계를 확인한다.

### 4) 실제 데이터로 학습 (데이터 필요)

실제 학습에는 2010~2024년 국내 종목 일봉·수급·공시·재무로 만든 패널이 필요하다. 이 데이터는 증권사·거래소 데이터라 저장소에 포함하지 않았다.
패널(`data/panel`)을 갖고 있다면 환경변수 `STOCKVIEW_DATA_ROOT`(또는 `rl/configs/base.yaml`의 `paths.data_root`) 아래에 두고 실행한다.

```bash
python -m rl.agent.ppo --run r11 --lambda-down 0.1 --K 5 --decide-every 20   --mask 1 --kappa-mode safety --trunc-boot 1 --total-return 1 --afford 1 --min-lot 3   --etf-max -1 --active-max 0.5 --etf-bias 4.5 --stock-bias -3 --ladder none   --reserve-max 0.05 --down-rel 1 --trail-k 99,99,99
```

결과는 `models/upper_ppo/r11/`(체크포인트·학습 로그)에 쌓이고, 학습 곡선은 `python -m rl.research.learning_curve`로 그린다.

## 6. 공개 범위

- **포함:** 강화학습 환경·에이전트·학습·검증 코드와 테스트, 설계서, 제출 자료
- **제외:** 시장 데이터(증권사·거래소 데이터는 재배포 불가), 실주문·계좌·텔레그램 운용 코드, 데이터 수집기(증권사 API), 운용 기록·작업 로그. 키·PIN 같은 비밀값은 원래부터 저장소에 두지 않는다
