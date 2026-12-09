"""야간·주말 작업 — 작업 스케줄러 \\StockView\\TrainUpper 가 부른다 (venv-train).

순서 (실패해도 다음 단계는 계속)
1. DART 공시·주식 수·배당 이어받기 → 학습 패널 다시 만들기 (오늘 일봉·수급 포함)
2. RL 그림자 결정 기록 (주문 없음, 모델별 experiments/shadow/{모델}.jsonl — 운용·바로 전·챌린저)
3. 규칙 후보 비교 — 시드 100·300·500만 (experiments/compare_*.json)
4. PPO 학습: 본 run 4개(+조기 종료 시 다음 시드) + 재검증 실험 대기열(EXP_SLOTS개씩, 5·6단계)
5. 기록 공개 (docs/live, 비공개 저장소일 때만)

시간: 평일 18:40 → 다음 날 07:00, 토·일 07:10 → 18:30. 로그: experiments/nightly_YYYYMMDD_HHMM.log

재부팅 뒤 이어서 (2026-11-12): 작업 스케줄러가 부팅할 때도 이 작업을 부른다. 학습 시간대(in_window)면 그대로
다시 돌고(학습은 run마다 last.pt에서 이어짐), 아니면 바로 끝난다 — 장 시간에 GPU·CPU를 쓰지 않게.
(11-12 03:20 Windows 업데이트 자동 재시작으로 학습이 3시간 반 일찍 끊긴 일). 시간대 밖에서 직접 돌리려면 --force.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, time
from pathlib import Path

from rl.config import load_config
from rl.paths import resolve_paths

# run 이름 → (λ, 특성 세트). v2 = 공시(G7)·재무(G6) 특성 추가 (재무는 2016-04 이후만 값이 있음)
# 2026-11-06: ETF 상한 30%·종목 위주 시작점(configs upper.action)으로 새로 학습. 옛 v1* run(ETF 77% 시작)은 멈춤
# 2026-11-09 과적합 대책(증강·2구간 검증·평균 점수·조기 종료)으로 r2_* 새로 시작. s30_*는 멈춤(지금 운용 모델 s30_l0@u6130은 유지)
# 2026-11-10: 종목 점수에서 시장 정보 제거 + KODEX 200 대비 보상 + 시간 손절(환경)으로 r3_* 새로 시작. r2_*는 멈춤
# 2026-11-10 1단계 결정: 평가·선택 기준을 'KODEX 200 총수익 그냥 보유'로(val_scheme 2win_tr) → r4_* 새로 시작(설정은 r3와 같음)
# 2026-11-18: r4 가족 12개(시드 3개씩)가 11-15까지 모두 조기 종료 → 그 뒤 야간 학습이 아무것도 안 돌았다(데이터만 쌓이고 모델은 그대로).
#   목표(데이터가 쌓일 때마다 수익이 오르는 RL)에 맞게 B1 수정 환경으로 r5 가족을 새로 시작. 설정은 r4와 같고 KL 검사만 minibatch(ppo 기본).
#   v3 = 재무·공시 포함(데이터 종류가 늘어날 때 성장하는지 보려고 v2 대신)
# 2026-11-19 r6 (사용자 승인, docs/verify/16·17): 보상 정확성 수정 — 살 수 없는 종목 마스킹, κ는 안전 상한에만, 시간 제한 이어 붙이기,
#   종목 배당 포함, 절대 하락 벌점 없음(λ 0). 바탕은 r5_l0(λ 0·v1·K 5·결정 5일·KL minibatch). 시드 5개를 4개씩 동시에.
#   r5 가족은 남은 시드 없이 멈춤(이미 학습된 best.pt는 비교·챌린저로 남김). 판정은 메커니즘(16번 4절) → 걷기식(17번 2-2)
# r7 (docs/verify/18, 사용자 11-23 승인): e6 기반(결정 20일, λ 0.1) + r6 마스킹·κ safety + A(관측에 1주 가격/평가액·ADV) + B(새 종목 최소 1주)
# r8 (사용자 11-24 결정 "ETF 상한 30%를 풀고 B로", docs/verify/22): KODEX 200 코어 + RL 기울이기.
#   r7 설정 + ETF 상한 없음 + 시작점 KODEX 200 약 90% + 종목 합 ≤ 50%(넘친 몫은 KODEX 200) + 최소 주문 반올림(min-lot 3).
#   '아무것도 안 함' = KODEX 200 그대로 = 초과 0 → 학습은 실력이 있을 때만 지수에서 벗어나게 된다. r7은 남은 시드(s3·s4)를 끝까지
# r9 (11-25, docs/verify/23): r8 시드 4개 모두 best = update 10(시작점)이고 학습할수록 KODEX를 팔아 단기채·현금으로 빠졌다
#   (종목은 2~5%). B는 '기본 KODEX, RL은 종목만 더/덜'이므로 단기채+현금 ≤ 5%(넘친 몫은 KODEX) + 하락 벌점은 KODEX보다 못한 날만(down-rel).
#   r7(시드 5개 끝)·r8(4개로 판정)은 더 돌리지 않는다
R7_EXTRA = ["--decide-every", "20", "--mask", "1", "--kappa-mode", "safety", "--trunc-boot", "1",
            "--total-return", "1", "--afford", "1"]
R8_EXTRA = [*R7_EXTRA, "--min-lot", "3", "--etf-max", "-1", "--active-max", "0.5",
            "--etf-bias", "4.5", "--stock-bias", "-3", "--ladder", "none"]
RUNS = {"r9": ("0.1", "v1")}
RUN_EXTRA = {"r7": [*R7_EXTRA, "--min-lot", "1"], "r8": R8_EXTRA,
             "r9": [*R8_EXTRA, "--reserve-max", "0.05", "--down-rel", "1"]}
# 2026-11-26 (docs/verify/24 3절 2번): 사전 기록 판정 2(best > update 150)가 실패로 정해지면 1,000 업데이트에서 멈춘다.
#   r8 4개는 best u10 뒤 3,000 업데이트(밤 하나)를 더 썼다. 이어 학습 중인 r9에도 명령 값으로 적용된다
STALL = ["--stall-at", "1000", "--stall-best", "150"]
RUN_EXTRA["r9"] = [*RUN_EXTRA["r9"], *STALL]
# r10 (12-01, docs/verify/30): r9 + 후보 = 시가총액 상위 200 (2016-04 전은 거래대금). r9 best는 종목을 거의 안 담았다 —
#   거래대금 상위엔 KODEX에 뒤지는 중소형이 섞여 기울일 곳이 없음. 시총 상위 200 안에선 같은 특성의 상위 10이 KODEX 대비 연 +2.7%(27번)
RUN_EXTRA["r10"] = [*RUN_EXTRA["r9"], "--cand", "mcap"]
# r11 (12-04, docs/verify/32): r9 + 트레일링 손절 끔(절대 −15%·시간 손절 유지). r10 미통과(best 종목 0/5).
#   분해: r9 선택 실력은 진짜(풀 대비 +2.4·+9.5%p)인데 트레일링 손절이 기울이기의 1/3을 현금으로 바꾸고 낙폭은 못 줄임(규칙 시험).
#   사용자 12-04: wf_r9 시드 0이 끝난 뒤 시작 → R11_GATE. 실운용 손절은 r11 통과 뒤 사용자 결정
RUN_EXTRA["r11"] = [*RUN_EXTRA["r9"], "--trail-k", "99,99,99"]
RUNS = {"r11": ("0.1", "v1")}
RUN_PARALLEL = {"r9": 4, "r10": 4, "r11": 4}        # 같은 설정의 시드를 동시에 몇 개
RUN_SEEDS = {"r9": 5, "r10": 5, "r11": 5}           # 설정당 시드 수 (없으면 SEEDS_PER_CONFIG)
R11_GATE_RUNS = [f"wf_r9_{y}" for y in range(2013, 2023)]   # 시드 0 (학습 끝 2013~2022)
R11_GATE_DATE = "2026-12-09"                                 # 시드 0 하나가 안 끝나도 이 날부터는 시작 (루프가 r11을 영영 미루지 않게)
R5_COMMON = ["--K", "5", "--decide-every", "5"]
# --kl-check epoch: r4 가족(다음 시드 포함)과 재검증 실험은 옛 KL 검사로 맞춘다 — 같은 바탕끼리 비교해야 하므로.
# 미니배치 검사(2026-11-11 수정)의 효과는 실험 e5_klmb로 따로 본다. 다음 세대(r5)부터는 minibatch(ppo 기본값)
COMMON = ["--K", "5", "--decide-every", "5", "--kl-check", "epoch"]
SEEDS_PER_CONFIG = 3            # 조기 종료되면 같은 설정을 다른 시드로 이어서 (GPU가 놀지 않게, 앙상블 후보)

# 재검증 실험 대기열 (docs/VERIFICATION_PLAN.md 5·6단계, 2026-11-10 1차). 본 학습 옆에서 EXP_SLOTS개씩.
# 공통 바탕 = r4_l01(λ 0.1, 특성 v1, K 5, 결정 5일, KODEX 200 총수익 기준). 조기 종료되면 끝난 것으로 본다.
EXP_SLOTS = 2                   # 본 학습 4자리 + 실험 2자리 (11-25 r9: r7 자리가 없어져 다시 2)
EXPERIMENTS = {
    # 2026-11-19 e6 = e5에서 가장 나았던 결정 20일(e5_d20 검증 +8.4%, 최고점이 학습 후반)을 B1 수정 환경·학습 시드 3개로 재현.
    #   e5는 실험당 시드 1개라 16개 중 최댓값은 운만으로도 +1.8σ(시드 표준편차 약 6%p) — e5_d20은 그 수준이라 재현해야 안다.
    #   비교 기준 = r5_l01 가족(λ 0.1·v1·결정 5일·같은 환경·KL minibatch). 사다리 끔 조합(노출↑, e5_ladnone +2.2%p)도 시드 3개.
    #   판정: 시드 3개 평균이 r5_l01 가족 평균보다 확실히 높고(시드 잡음상 약 10%p 차이가 있어야 우연과 구별) 학습이 후반까지 좋아지면
    #   다음 세대 기본 설정 후보. 대기열 맨 앞(wf_v5는 모델 4개라 성장 판정이 원리적으로 불가 — 13번 문서)
    "e6_d20_s0":     ["--lambda-down", "0.1", "--decide-every", "20", "--seed", "0"],
    "e6_d20_s1":     ["--lambda-down", "0.1", "--decide-every", "20", "--seed", "1"],
    "e6_d20_s2":     ["--lambda-down", "0.1", "--decide-every", "20", "--seed", "2"],
    "e6_d20lad_s0":  ["--lambda-down", "0.1", "--decide-every", "20", "--ladder", "none", "--seed", "0"],
    "e6_d20lad_s1":  ["--lambda-down", "0.1", "--decide-every", "20", "--ladder", "none", "--seed", "1"],
    "e6_d20lad_s2":  ["--lambda-down", "0.1", "--decide-every", "20", "--ladder", "none", "--seed", "2"],
    # 2026-11-19 e7 = 강의(강화학습개론 09 PPO, ex022·023) 대조 검토에서 나온 수정. 근거·판정: docs/verify/14_ppo_lecture_review_2026-11-19.md
    #   바탕 = r5_l01 가족(λ 0.1·v1·결정 5일·KL minibatch), 시드 3개씩. 세 묶음은 누적: fix ⊂ grp, fix ⊂ rel
    #   fix = 보상 정규화(×100 대신) + 시간 제한 이어 붙이기 — PPO 구현 교정, 성과보다 학습 안정(vloss·g_v/g_pg·시드 간 차이)을 본다
    #   grp = fix + 같은 시작일 환경 4개씩 묶어 형제 대비 보상(GRPO식) — 시장·시기 잡음 제거, 기대 효과 가장 큼
    #   rel = fix + 하락 벌점을 KODEX 200 대비로 + 종목 배당 포함 — 보상이 '시장 노출'을 벌하지 않게
    "e7_fix_s0":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--seed", "0"],
    "e7_fix_s1":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--seed", "1"],
    "e7_fix_s2":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--seed", "2"],
    "e7_grp_s0":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--group", "4", "--seed", "0"],
    "e7_grp_s1":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--group", "4", "--seed", "1"],
    "e7_grp_s2":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--group", "4", "--seed", "2"],
    "e7_rel_s0":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--down-rel", "1", "--total-return", "1", "--seed", "0"],
    "e7_rel_s1":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--down-rel", "1", "--total-return", "1", "--seed", "1"],
    "e7_rel_s2":    ["--lambda-down", "0.1", "--rew-norm", "1", "--trunc-boot", "1", "--down-rel", "1", "--total-return", "1", "--seed", "2"],
    # 2026-11-12 방법 B: 팩터 기본 점수 + RL 보정. e5_v3(같은 특성, 기본 점수 없음)와 비교 → 기본 점수 효과. r5 결정용이라 맨 앞
    "e5_prior":    ["--lambda-down", "0.1", "--feats", "v3", "--prior", "1"],
    "e5_ladnone":  ["--lambda-down", "0.1", "--ladder", "none"],
    "e5_ladrelax": ["--lambda-down", "0.1", "--ladder", "relaxed"],
    "e5_tpen":     ["--lambda-down", "0.1", "--turnover-pen", "0.002"],
    "e5_d20":      ["--lambda-down", "0.1", "--decide-every", "20"],
    "e5_k8":       ["--lambda-down", "0.1", "--K", "8"],
    "e5_v3":       ["--lambda-down", "0.1", "--feats", "v3"],
    "e5_tr":       ["--lambda-down", "0.1", "--total-return", "1"],
    "e5_a2c":      ["--lambda-down", "0.1", "--algo", "a2c"],
    "e5_trail":    ["--lambda-down", "0.1", "--trail-k", "4,4.5,5"],     # 손절이 회전율의 큰 원인(5단계 1차)
    "e5_lr":       ["--lambda-down", "0.1", "--lr", "1e-4"],          # 5단계: 후반 KL 과대(0.03~0.07) → 학습률 낮춤
    "e5_klmb":     ["--lambda-down", "0.1", "--kl-check", "minibatch"],  # 미니배치마다 KL 검사(갱신 전, 1.5×0.03 넘으면 중단)
    "wf_2016":     ["--lambda-down", "0.1", "--train-end", "2016-12-31", "--wf-val", "2017-01-02:2018-12-28"],
    "wf_2018":     ["--lambda-down", "0.1", "--train-end", "2018-12-31", "--wf-val", "2019-01-02:2020-12-30"],
    "wf_2020":     ["--lambda-down", "0.1", "--train-end", "2020-12-31", "--wf-val", "2021-01-04:2022-12-29"],
    "wf_2022":     ["--lambda-down", "0.1", "--train-end", "2022-12-31", "--wf-val", "2023-01-02:2024-12-30"],
    # 2026-11-18 성장 곡선(rl.research.growth --prefix wf_v5): B1 수정 환경으로 학습 끝을 2년씩 늘린 걷기식.
    # 같은 시험 구간에서 학습 끝이 늦을수록 초과수익이 오르는가 = "데이터가 쌓일수록 성장"을 직접 잰다.
    # 2014를 더해 2017-18부터 시험 칸이 생김. wf_v5_2022의 시험(2025~)은 최종 시험 뒤에 연다
    "wf_v5_2014":  ["--lambda-down", "0.1", "--train-end", "2014-12-31", "--wf-val", "2015-01-02:2016-12-29"],
    "wf_v5_2016":  ["--lambda-down", "0.1", "--train-end", "2016-12-31", "--wf-val", "2017-01-02:2018-12-28"],
    "wf_v5_2018":  ["--lambda-down", "0.1", "--train-end", "2018-12-31", "--wf-val", "2019-01-02:2020-12-30"],
    "wf_v5_2020":  ["--lambda-down", "0.1", "--train-end", "2020-12-31", "--wf-val", "2021-01-04:2022-12-29"],
    "wf_v5_2022":  ["--lambda-down", "0.1", "--train-end", "2022-12-31", "--wf-val", "2023-01-02:2024-12-30"],
}
# 2026-11-19 (docs/verify/17 3절): e6·e7은 고치기 전 보상 위의 실험이라 r6 뒤로 — 대기열은 성장 곡선 wf_v5 남은 것부터
EXPERIMENTS = {**{k: v for k, v in EXPERIMENTS.items() if k.startswith("wf_v5")},
               **{k: v for k, v in EXPERIMENTS.items() if not k.startswith("wf_v5")}}
# 2026-11-24 걷기식 레시피 (18번 4절·19번 5절 5번·20번 D): r7 설정 그대로 학습 끝만 매년 2013~2022, 선택 = 다음 2년.
# 성장 판정에 모델 5개 이상 필요(13번) → 학습 끝 10개 × 시드 2. 시드 0 전부 먼저(성장 판정이 빨리 가능), 그다음 시드 1.
# 시험(2025~)은 쓰지 않는다: 2022 끝의 선택 구간 = 2023-24, growth의 시험 칸은 학습 끝 뒤 2019-20·2021-22·2023-24 중 겹치지 않는 것.
# min-lot 2: r7과 같되 최소 1주 보정을 단기채·현금에서도 (r7_s3 = 채권 위주라 23~28% 못 삼, 11-24 r7_check)
R7_RECIPE = ["--lambda-down", "0.1", "--decide-every", "20", "--mask", "1", "--kappa-mode", "safety", "--trunc-boot", "1",
             "--total-return", "1", "--afford", "1", "--min-lot", "2"]
_WF_VAL = {2013: "2014-01-02:2015-12-30", 2014: "2015-01-02:2016-12-29", 2015: "2016-01-04:2017-12-28",
           2016: "2017-01-02:2018-12-28", 2017: "2018-01-02:2019-12-30", 2018: "2019-01-02:2020-12-30",
           2019: "2020-01-02:2021-12-30", 2020: "2021-01-04:2022-12-29", 2021: "2022-01-03:2023-12-28",
           2022: "2023-01-02:2024-12-30"}
EXPERIMENTS.update({f"wf_r7_{y}" + (f"_s{k}" if k else ""): [*R7_RECIPE, "--train-end", f"{y}-12-31", "--wf-val", v,
                                                            "--seed", str(k)]
                    for k in (0, 1) for y, v in _WF_VAL.items()})
# 2026-11-26 e8 (docs/verify/20 제안 A · 24 3절 4번): r9 + 종목 점수 보조 손실(ListNet, 다음 결정 구간 수익 순위) — r9와 병행.
#   근거: 가격은 행동과 무관 → 후보 모두의 결과를 안다(완전 정보)인데 PPO는 포트폴리오 보상 1개만 쓴다. KL의 70~93%가 비중 쪽(21번 2절).
#   판정(사전 기록, 24번·ppo 로그): ① aux_ic(학습 롤아웃 점수↔라벨 상관)가 0.05 이상으로 오르나 ② r9와 시드 짝 비교로 best·학습 끝 검증
#   ③ act_share(종목 몫)가 유지되나(0으로 가면 KODEX 수렴 = 신호 없음). 대기열 맨 앞(wf_r7보다 먼저)
# 2026-12-01 (verify/29): wf_r7이 끝나면 대기열이 비어 GPU가 논다 → r9 레시피 걷기식. r9 = 판정 2 첫 통과(5/5) 구조라
#   지금 기준 모델의 '데이터가 쌓일수록 성장'을 잰다. KODEX 코어라 시드 잡음이 r7(같은 학습 끝 시드 차 최대 21%p)보다 작을 것 → 성장 검출력↑.
#   학습 끝 2013~2022 × 시드 2, 시드 0 먼저. 2025~ 안 씀(2022 끝의 선택 = 2023-24). growth가 체크포인트의 --ladder none으로 평가.
EXPERIMENTS.update({f"wf_r9_{y}" + (f"_s{k}" if k else ""): ["--lambda-down", "0.1", *RUN_EXTRA["r9"], "--train-end", f"{y}-12-31",
                                                            "--wf-val", v, "--seed", str(k)]
                    for k in (0, 1) for y, v in _WF_VAL.items()})
# wf_r11 (12-06, docs/verify/33): r11이 사전 기록 판정 3(best 종목 비중 ≥ 5%: 4/5)·4(best 평균 +4.7% > 0)를 잠정 통과 → 30·32번 5항대로 걷기식.
#   r11 = r9 + 트레일링 손절 끔. wf_r9와 같은 칸(학습 끝 2013~2022 × 시드 2, 시드 0 먼저), wf_r9 뒤. growth가 체크포인트의 ladder·trail_k로 평가.
EXPERIMENTS.update({f"wf_r11_{y}" + (f"_s{k}" if k else ""): ["--lambda-down", "0.1", *RUN_EXTRA["r11"], "--train-end", f"{y}-12-31",
                                                             "--wf-val", v, "--seed", str(k)]
                    for k in (0, 1) for y, v in _WF_VAL.items()})
# wf_r11n (12-08, docs/verify/34): r11의 종목 비중은 u1000~2000에 생겼다(s2·s3 u1000 2% → u2000 32~40%). 그런데 STALL(u1000에 best ≤ u150이면 멈춤)이
#   wf_r11 시드 0 중 2015·2017·2021(+2013_s1)을 u1000에 끊어 KODEX 시점이 best가 됐다. STALL만 끄고(--stall-at 0) 시드 0 × 10개. wf_r11 뒤.
EXPERIMENTS.update({f"wf_r11n_{y}": ["--lambda-down", "0.1", *RUN_EXTRA["r11"], "--stall-at", "0", "--train-end", f"{y}-12-31",
                                     "--wf-val", v, "--seed", "0"] for y, v in _WF_VAL.items()})
E8 ={f"e8_aux_s{k}": ["--lambda-down", "0.1", *RUN_EXTRA["r9"], "--aux-rank", "1.0", "--seed", str(k)] for k in range(5)}
# 2026-12-09 e9 알고리즘 비교 (제출 검토 요청, 사전 기록은 docs/verify/35): r11 설정 그대로 학습 알고리즘만 바꿈, 시드 3개씩.
#   e9_noclip: K=10 epoch, clip 없음, KL 중단 없음 = 강의 09 p22 'No clipping or penalty'
#   e9_a2c:    갱신 1회, clip 없음(--algo a2c) = 사실상 A2C. 비교 대상 = r11 시드 0~2 (PPO, clip 0.2 + KL 중단)
E9 = {**{f"e9_noclip_s{k}": ["--lambda-down", "0.1", *RUN_EXTRA["r11"], "--clip-eps", "0", "--target-kl", "1e9", "--seed", str(k)] for k in range(3)},
      **{f"e9_a2c_s{k}": ["--lambda-down", "0.1", *RUN_EXTRA["r11"], "--algo", "a2c", "--seed", str(k)] for k in range(3)}}
# 12-09 사용자: 제출 마감이라 알고리즘 비교는 뺀다 → E9는 정의만 남기고 대기열에 넣지 않음(다시 하려면 아래에 **E9 추가)
EXPERIMENTS = {**E8, **EXPERIMENTS}
SHADOW_RUN = "live"                                         # 운용에 고정된 모델(rl.agent.select)
# 챌린저 = 본 run들의 그날 best.pt. 운용 모델과 같은 날부터 '그랬다면' 결정을 쌓아 교체 판단(관문 3)에 쓴다
CHALLENGERS = ["r4_l0", "r4_l01", "r4_l03", "r4v2_l01", "r5_l0", "r5_l01", "r5_l03", "r5v3_l01", "r6", "r7", "r8", "r9", "r10", "r11"]   # best.pt 생기면부터


def in_window(now: datetime) -> bool:
    """학습 시간대인가: 매일 18:40 ~ 다음 날 06:30, 토·일은 07:10 ~ 18:00도.
    끝 30분 전부터는 새로 시작하지 않는다(시작 준비·저장 시간, 장 전 trader 07:00 아침 작업)."""
    t = now.time()
    if t >= time(18, 40) or t < time(6, 30):
        return True
    return now.weekday() >= 5 and time(7, 10) <= t < time(18, 0)


def until_for(now: datetime) -> str:
    if now.weekday() >= 5 and 6 <= now.hour < 18:          # 주말 낮
        return "18:30"
    return "07:00"


def _stopped(models: Path, run: str) -> bool:
    """조기 종료된 run인가 (log.jsonl 마지막 줄들에 early_stop)."""
    f = models / "upper_ppo" / run / "log.jsonl"
    if not f.exists():
        return False
    try:
        with open(f, "rb") as fh:
            fh.seek(max(0, f.stat().st_size - 20000))
            tail = fh.read().decode("utf-8", "ignore")
        return '"early_stop"' in tail
    except OSError:
        return False


def _gate_ok(models: Path, base: str, today: str | None = None) -> bool:
    """본 학습 시작 조건. r11 = wf_r9 시드 0이 모두 조기 종료됐거나 R11_GATE_DATE가 지났을 때 (사용자 12-04)."""
    if base != "r11":
        return True
    today = today or datetime.now().strftime("%Y-%m-%d")
    return today >= R11_GATE_DATE or all(_stopped(models, r) for r in R11_GATE_RUNS)


def _next_run(models: Path, run: str, n_seeds: int | None = None, busy=()) -> tuple[str, int] | None:
    """설정 run의 시드 차례(run, run_s1, run_s2 …) 중 아직 조기 종료되지 않았고 지금 돌고 있지 않은 첫 번째."""
    for k in range(n_seeds or SEEDS_PER_CONFIG):
        name = run if k == 0 else f"{run}_s{k}"
        if name not in busy and not _stopped(models, name):
            return name, k
    return None


def main() -> int:
    now = datetime.now()
    if not in_window(now) and "--force" not in sys.argv:
        print(f"{now:%H:%M} 학습 시간대가 아님 — 끝냄 (부팅 때 불린 경우. 직접 돌리려면 --force)")
        return 0
    paths = resolve_paths(load_config()).ensure()
    log = paths.experiments / f"nightly_{now:%Y%m%d_%H%M}.log"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    py = sys.executable
    with open(log, "w", encoding="utf-8") as f:
        def step(title, cmd):
            f.write(f"\n--- {title}: {' '.join(cmd)} ---\n")
            f.flush()
            return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)

        if now.hour >= 17 or now.weekday() >= 5:            # 야간(또는 주말): 오늘 데이터 반영
            # DART: 이번 달 공시 갱신(약 50회) + 주식 수·배당 이어받기(하루 예산 안에서, 4~5일이면 완료)
            step("dart events", [py, "-m", "rl.data.dart_events", "--backfill"])
            step("panel", [py, "-m", "rl.data.panel"])
            step("shadow", [py, "-m", "rl.agent.shadow", "--run", SHADOW_RUN])
            # 바로 전 운용 모델도 계속 기록 — 교체 후 자동 되돌리기가 "옛 모델이었다면"과 비교한다 (trader._rollback_check)
            step("shadow prev", [py, "-m", "rl.agent.shadow", "--run", "prev"])
            for ch in CHALLENGERS:                          # 챌린저 그림자(재검증 7단계): 주문 없이 전진 기록
                step(f"shadow {ch}", [py, "-m", "rl.agent.shadow", "--run", ch])
            for seed in ("1000000", "3000000", "5000000"):
                step(f"compare {seed}", [py, "-m", "rl.env.compare", "--seed", seed])
            if now.weekday() == 5 and now.hour < 12:         # 토요일 아침: 목표 점검용 주간 장부 (2026-11-18)
                step("drivers (수익 요인 장부)", [py, "-m", "rl.research.drivers"])
                # 2026-11-19: 학습 끝까지의 데이터로만 특성 선택·가중치 → 다음 해부터 표본 밖, KODEX 200 대비, 성장 판정(순열 p)
                step("drivers_wf (걷기식 수익 요인·신호 성장)", [py, "-m", "rl.research.drivers_wf"])
                # 2026-11-29 (verify/28): 대형주 후보 특성(반도체 민감도·순매수/시총) — 자료가 쌓여 학습 끝 안에서 선택되는지
                step("largecap_feats (대형주 후보 특성)", [py, "-m", "rl.research.largecap_feats", "--top-n", "200"])
                step("growth wf (성장 곡선, 옛 걷기식)",[py, "-m", "rl.research.growth", "--prefix", "wf"])
                step("growth wf_v5 (성장 곡선)", [py, "-m", "rl.research.growth", "--prefix", "wf_v5"])
                step("growth wf_r7 (성장 곡선, r7 레시피)", [py, "-m", "rl.research.growth", "--prefix", "wf_r7"])
                step("growth wf_r7 + 시드 1", [py, "-m", "rl.research.growth", "--prefix", "wf_r7", "--seeds"])
                step("growth wf_r9 + 시드 1 (성장 곡선, r9 레시피)", [py, "-m", "rl.research.growth", "--prefix", "wf_r9", "--seeds"])
                step("growth wf_r11 + 시드 1 (성장 곡선, r11 레시피)", [py, "-m", "rl.research.growth", "--prefix", "wf_r11", "--seeds"])
                step("growth wf_r11n (r11, u1000 멈춤 끔)", [py, "-m", "rl.research.growth", "--prefix", "wf_r11n"])
                step("profit_decomp (수익 분해)", [py, "-m", "rl.research.profit_decomp"])
        until = until_for(now)
        f.write(f"\n--- train until {until}: {RUNS} ---\n")
        f.flush()
        procs = []
        if now.hour >= 17 or now.weekday() >= 5:
            # 주식 수·배당 수집(약 1시간, 네트워크만)은 학습과 동시에 — 학습 시작을 늦추지 않는다. 다음 패널부터 반영
            df = open(paths.experiments / "dart_shares.log", "a", encoding="utf-8")
            procs.append(("dart_shares", df, subprocess.Popen(
                [py, "-m", "rl.data.dart_shares", "--budget", "12000"], stdout=df, stderr=subprocess.STDOUT, env=env)))
        train: list = []

        def launch(base: str):
            if not _gate_ok(paths.models, base):
                f.write(f"{base}: 시작 조건 전(wf_r9 시드 0이 다 끝나거나 {R11_GATE_DATE}) — 실험으로 채움\n")
                f.flush()
                return None
            n_seeds = RUN_SEEDS.get(base, SEEDS_PER_CONFIG)
            nxt = _next_run(paths.models, base, n_seeds, busy={x[1] for x in train})
            if nxt is None:
                f.write(f"{base}: 남은 시드 없음(시드 {n_seeds}개 조기 종료 또는 진행 중) — 새로 시작 안 함\n")
                f.flush()
                return None
            name, k = nxt
            lam, feats = RUNS[base]
            rf = open(paths.experiments / f"train_{name}.log", "a", encoding="utf-8")
            rf.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M} λ={lam} seed={k} until {until} ===\n")
            rf.flush()
            p = subprocess.Popen([py, "-m", "rl.agent.ppo", "--run", name, "--until", until, "--lambda-down", lam,
                                  "--feats", feats, "--seed", str(k), *(R5_COMMON if base.startswith(("r5", "r6", "r7", "r8", "r9", "r10", "r11")) else COMMON), *RUN_EXTRA.get(base, [])],
                                 stdout=rf, stderr=subprocess.STDOUT, env=env)
            f.write(f"시작: {name} (시드 {k})\n")
            f.flush()
            return (base, name, rf, p)

        import time as _time
        from rl.agent.ppo import deadline
        t_end = deadline(until)
        queue = [e for e in EXPERIMENTS if not _stopped(paths.models, e)]

        def launch_exp():
            if not queue or _time.time() > t_end - 1800:
                return None
            name = queue.pop(0)
            ex = EXPERIMENTS[name]
            rf = open(paths.experiments / f"train_{name}.log", "a", encoding="utf-8")
            rf.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M} 실험 {' '.join(ex)} until {until} ===\n")
            rf.flush()
            extra = [] if "--K" in ex else ["--K", "5"]
            extra += [] if "--decide-every" in ex else ["--decide-every", "5"]
            if "--kl-check" not in ex and not name.startswith(("wf_v5", "wf_r7", "wf_r9", "wf_r11", "e6_", "e7_", "e8_", "e9_")):   # wf_v5·e6·e7은 r5와 같게 minibatch(ppo 기본)
                extra += ["--kl-check", "epoch"]                            # 바탕 r4_l01과 같은 KL 검사
            pr = subprocess.Popen([py, "-m", "rl.agent.ppo", "--run", name, "--until", until, *ex, *extra],
                                  stdout=rf, stderr=subprocess.STDOUT, env=env)
            f.write(f"실험 시작: {name}\n")
            f.flush()
            return ("__exp__", name, rf, pr)

        # 본 학습 자리: 그 설정의 시드가 다 끝났으면 실험 대기열로 채운다 (11-24: r7 시드가 끝나 GPU가 놀던 문제, 19번 1절)
        for b in RUNS:
            for _ in range(RUN_PARALLEL.get(b, 1)):
                x = launch(b) or launch_exp()
                if x:
                    train.append(x)
        for _ in range(EXP_SLOTS):
            x = launch_exp()
            if x:
                train.append(x)
        rc = 0
        while train:
            _time.sleep(60)
            for item in list(train):
                base, name, rf, p = item
                code = p.poll()
                if code is None:
                    continue
                rf.close()
                train.remove(item)
                f.write(f"{name}: 종료 코드 {code}\n")
                f.flush()
                rc = rc or code
                if base == "__exp__":                       # 실험 하나가 끝나면 다음 실험
                    nxt = launch_exp()
                    if nxt:
                        train.append(nxt)
                    continue
                # 조기 종료로 일찍 끝났고 시간이 30분 넘게 남았으면 다음 시드로 이어서
                if _stopped(paths.models, name) and _time.time() < t_end - 1800:
                    nxt = launch(base) or launch_exp()
                    if nxt:
                        train.append(nxt)
        for run, rf, p in procs:                            # DART 수집
            code = p.wait()
            rf.close()
            f.write(f"{run}: 종료 코드 {code}\n")
        step("select upgrade", [py, "-m", "rl.agent.select", "--upgrade"])   # 새 방식 통과 모델이 생기면 운용 교체
        step("publish", [py, "-m", "rl.ops.publish"])
        return rc


if __name__ == "__main__":
    sys.exit(main())
