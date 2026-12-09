"""팩터 기본 점수 + RL 보정 (2026-11-12 사용자 결정 '방법 B').

종목 점수 = prior_scale × 기본 점수 + resid_cap × tanh(RL 보정 / resid_cap)
- 기본 점수: 재검증 3단계에서 **2010~2018 구간만으로** 잰 순위 IC(다음 20일)를 가중치로, 그날 후보 안 순위(0~1)를
  가중 합한 뒤 후보 안에서 표준화. 검증 구간(2019-20, 2023-24)과 최종 시험(2025~)은 가중치에 쓰지 않았다.
- RL 보정: 신경망 점수. 마지막 층이 0 근처에서 시작하므로 처음에는 기본 점수 그대로 고르고,
  보정은 ±resid_cap(로짓)을 넘을 수 없다 → RL이 아무것도 못 배워도 데이터가 검증된 방향으로 쓰이고,
  RL은 그 위에서 순서를 바꾸는 만큼만 영향을 준다.
- 비중(Dirichlet)·ETF·채권·현금 배분은 그대로 RL이 정한다. 기본 점수는 '어떤 종목을 고르나'에만 들어간다.

가중치는 체크포인트 args["prior_beta"]에 그대로 저장한다 — 나중에 PRIOR_IC를 고쳐도 옛 모델은 바뀌지 않는다.
"""
from __future__ import annotations

import numpy as np
import torch

from rl.agent.net import UpperNet
from rl.agent.obs import N_G, N_H
from rl.common import CASH, ETF

# docs/verify/03_data.md 3절 '2010-18' 열 (다음 20일 순위 IC). 방향(부호)과 상대 크기만 쓴다.
# 넣지 않은 것: rs_20(ret_20과 같은 순위), 순매수 방향 6개(신호 없음), mom_12_1·mom_6_1(부호가 기간마다 바뀜),
# vol_10(vol_20과 중복), vratio_20(약함), disc_any_20·disc_severe_60(중복·희소, 중대 악재는 규칙으로 매도)
PRIOR_IC = {
    "ivol_60": -0.120,        # 고유변동성 낮을수록 좋음
    "vol_20": -0.117,         # 변동성 낮을수록 좋음
    "inst_part_20": +0.124,   # 외국인·기관 참여도 높을수록 좋음
    "fin_opm": +0.054,        # 영업이익률
    "fin_roe": +0.047,        # ROE
    "fin_sales_yoy": +0.014,  # 매출 성장
    "ret_20": -0.053,         # 단기 반전
    "ma60_gap": -0.049,
    "ma120_gap": -0.046,
    "illiq_20": -0.049,       # 거래가 너무 적은 종목 불리
    "disc_bad_20": -0.013,    # 최근 악재 공시
    "disc_good_20": +0.012,   # 최근 호재 공시
}


def prior_beta(feats: list[str]) -> list[float]:
    """관측 X의 열(특성 순서 + 마지막 결측 표시)에 맞춘 가중치. 특성 세트에 없는 것은 빠진다(v1이면 재무·공시 없음)."""
    return [float(PRIOR_IC.get(f, 0.0)) for f in feats] + [0.0]


def prior_scores(X: np.ndarray, beta: list[float]) -> np.ndarray:
    """X [N, F+1] (순위 0~1, 결측 0.5) → 후보 안 표준화한 기본 점수 [N]. 결측은 0.5라 그 특성은 중립."""
    p = (X - 0.5) @ np.asarray(beta, dtype=np.float32)
    sd = p.std()
    return (p - p.mean()) / sd if sd > 1e-8 else p * 0.0


def build_net(builder, args: dict, etf_bias: float = 3.0, stock_bias: float = -2.0) -> UpperNet:
    """체크포인트 args로 신경망을 만든다(기본 점수 설정 포함). 옛 체크포인트(prior 없음)는 예전 그대로."""
    builder.set_cand(args.get("cand") or "tv20")    # r10: 후보 = 시가총액 상위 (옛 체크포인트 = 거래대금)
    builder.afford = bool(args.get("afford", 0))    # r7 A — n_feat가 바뀌므로 신경망을 만들기 전에
    builder.min_lot = int(args.get("min_lot", 0) or 0)   # r7 B (1 = ETF에서, 2 = ETF·단기채·현금에서, 3 = 반올림)
    am = args.get("active_max")
    builder.active_max = float(am) if am is not None and float(am) > 0 else None   # r8 종목 합 상한
    rm = args.get("reserve_max")
    builder.reserve_max = float(rm) if rm is not None and float(rm) >= 0 else None  # r9 단기채+현금 상한
    if args.get("etf_bias") is not None:            # r8: 코어(KODEX 200) 위주 시작점 — 체크포인트 args가 이긴다
        etf_bias = float(args["etf_bias"])
    if args.get("stock_bias") is not None:
        stock_bias = float(args["stock_bias"])
    pb = args.get("prior_beta") if args.get("prior") else None
    if pb is not None and len(pb) != builder.n_feat:
        raise ValueError(f"prior_beta 길이 {len(pb)} ≠ 관측 특성 {builder.n_feat} — 특성 세트가 다름")
    builder.mask = bool(args.get("mask", 0))        # r6 행동 마스킹: 학습·검증·그림자·운용 결정이 같은 규칙을 쓴다
    return UpperNet(builder.n_feat, N_H, builder.n_market, N_G, etf_bias=etf_bias, stock_bias=stock_bias,
                    stock_ctx=args.get("stock_ctx", True), prior_beta=pb,
                    prior_scale=float(args.get("prior_scale") or 2.0), resid_cap=float(args.get("resid_cap") or 2.0))


class PriorPolicy:
    """비교용: 기본 점수 상위 K개만 (RL 보정 없음). 구조는 2단계 베이스라인과 같게 — 종목 stock_w를 K등분 + KODEX 200 나머지.
    RL(기본 점수 + 보정)이 이것보다 나은지가 'RL이 더한 가치'다."""

    def __init__(self, builder, K: int = 5, stock_w: float = 0.70):
        self.b, self.K, self.stock_w = builder, K, stock_w
        self.beta = prior_beta(builder.feats)
        self.__name__ = f"prior{K}"

    def __call__(self, view, env) -> dict:
        o = self.b.build(env)
        if not len(o.codes):
            return {ETF: 0.99, CASH: 0.01}
        p = prior_scores(o.X, self.beta)
        picks = [o.codes[i] for i in np.argsort(-p, kind="stable")[: self.K]]
        w = {c: self.stock_w / len(picks) for c in picks}
        w[CASH] = 0.01
        w[ETF] = 1.0 - 0.01 - self.stock_w
        return w

