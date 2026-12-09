"""상위 Agent PPO 학습 (설계서 7·9장, 하이퍼파라미터 9.5절).

    backend\\venv-train\\Scripts\\python.exe -m rl.agent.ppo --run v1 --until 06:50     # 야간 학습 (이어서)
    ... --updates 3 --envs 2 --rollout 64                                               # 빠른 점검

- 학습 구간 2010-01 ~ 2022-12 (에피소드 252거래일, 시작 무작위, 시드 100·300·500만 원 무작위 — P11)
- 검증 구간 2023-01 ~ 2024-12: 1·3·5백만 원 각각 결정적 정책으로 평가.
  best = 위험 조건(변동성·최대 낙폭 ≤ KOSPI200, 설계서 2.3)을 세 시드 모두 만족한 것 중
  'KODEX 200만 보유'(같은 환경·비용) 대비 평균 초과수익 최대. 가격지수 대비가 아니다 — ETF 분배금만으로 +2%가 나온다
- 정책 출력의 ETF 비중 ≤ etf_max(기본 30%, configs upper.action) — RL이 종목을 직접 고른다
- 2025-01 이후(최종 테스트)는 열지 않는다.
- 체크포인트: models/upper_ppo/{run}/last.pt, best.pt, log.jsonl / 실험 기록: experiments/registry.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from rl.agent.net import UpperNet, dir_alpha, logprob, pl_logprob, sample_action
from rl.agent.prior import build_net, prior_beta
from rl.agent.obs import G6_FEATS, G7_FEATS, N_G, N_H, ObsBuilder
from rl.common import BOND, CASH, ETF, SPECIAL
from rl.config import load_config
from rl.env.policies import etf_only
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths

TRAIN = ("2010-01-04", "2022-12-31")
VAL = ("2023-01-02", "2024-12-31")
# 2026-11-09 과적합 대책: 2019-20(코로나 폭락·반등)을 학습에서 빼고 두 번째 검증 구간으로 쓴다 (val_scheme "2win")
HOLDOUT_2019 = ("2019-01-02", "2020-12-30")
# 낙폭 사다리 변형 (재검증 1단계 결정 → 5단계 비교). current = configs 그대로
LADDERS = {
    "none": [],
    "relaxed": [{"stage": 1, "dd": -0.10, "cap": 1.00, "no_new": False},
                {"stage": 2, "dd": -0.15, "rel_excess20": -0.03, "cap": 0.85, "no_new": False},
                {"stage": 3, "dd": -0.20, "rel_excess20": -0.03, "dd_abs": -0.30, "cap": 0.70, "no_new": True},
                {"stage": 4, "dd": -0.30, "rel_excess20": -0.03, "seed_floor": 0.60, "cap": 0.50, "no_new": True}],
}
VAL_WINDOWS = {"1win": [VAL], "2win": [HOLDOUT_2019, VAL],
               # 2win_tr (2026-11-10 1단계 결정): 같은 2구간, 기준 = KODEX 200 총수익 그냥 보유(방패 없음).
               # 예전 2win의 기준(같은 환경의 'ETF만', 사다리 비용 포함)은 2019-20에 연 −14%p 낮은 기준이었다
               "2win_tr": [HOLDOUT_2019, VAL]}
SEEDS = (1_000_000, 3_000_000, 5_000_000)
EXTRA = ("mom_12_1", "mom_6_1", "ret_1", "ret_5", "ret_10", "ret_20", "ma20_gap", "ma60_gap", "ma120_gap",
         "vol_10", "ivol_60", "illiq_20", "vratio_20", "tv_20", "rs_20", "frgn_int_1", "frgn_int_5",
         "frgn_int_20", "orgn_int_1", "orgn_int_5", "orgn_int_20", "inst_part_20", *G7_FEATS, *G6_FEATS)


# ── 관측 → 텐서 ──────────────────────────────────────────
def to_batch(obs_list, n_pad: int, device):
    B, F = len(obs_list), obs_list[0].X.shape[1]
    X = np.zeros((B, n_pad, F), np.float32)
    H = np.zeros((B, n_pad, N_H), np.float32)
    pad = np.ones((B, n_pad), bool)
    for b, o in enumerate(obs_list):
        n = min(len(o.codes), n_pad)
        X[b, :n], H[b, :n], pad[b, :n] = o.X[:n], o.H[:n], False
    M = np.stack([o.M for o in obs_list])
    G = np.stack([o.G for o in obs_list])
    t = lambda a: torch.from_numpy(a).to(device)
    return t(X), t(H), t(M), t(G), t(pad)


def nosel_batch(obs_list, n_pad: int, device):
    """r6 행동 마스킹 [B,n_pad] bool (True = 고를 수 없음). 마스킹을 안 쓰면 None."""
    if all(o.nosel is None for o in obs_list):
        return None
    m = np.zeros((len(obs_list), n_pad), bool)
    for b, o in enumerate(obs_list):
        if o.nosel is not None:
            n = min(len(o.codes), n_pad)
            m[b, :n] = o.nosel[:n]
    return torch.from_numpy(m).to(device)


def apply_mask(s: torch.Tensor, nosel) -> torch.Tensor:
    """점수 s에 마스크 적용(−inf = 선택 불가, Plackett–Luce가 자연히 제외). 롤아웃과 갱신에 같은 마스크를 써야 비율이 맞다."""
    return s if nosel is None else s.masked_fill(nosel, float("-inf"))


def to_weights(obs, sel_row: np.ndarray, w_row: np.ndarray, K: int) -> dict:
    out = {ETF: float(w_row[K]), BOND: float(w_row[K + 1]), CASH: float(w_row[K + 2])}
    for j in range(K):
        i = int(sel_row[j])
        if i >= 0 and i < len(obs.codes):
            out[obs.codes[i]] = out.get(obs.codes[i], 0.0) + float(w_row[j])
        else:
            out[CASH] += float(w_row[j])                       # 빈 칸 → 현금
    return out


def hold_select(scores: np.ndarray, held: np.ndarray, K: int, hold_rank: int) -> np.ndarray:
    """보유 종목 유지 구간(재검증 5단계 회전율 대책): 점수 상위 hold_rank 안의 보유 종목은 남기고, 남은 칸을 점수 순으로 채운다.
    scores [N] (−inf = 불가), held [N] bool → 선택 인덱스 [K] (점수 내림차순, 빈 칸 −1). hold_rank ≤ K면 그냥 상위 K."""
    ok = np.isfinite(scores)
    order = [int(i) for i in np.argsort(-np.where(ok, scores, -np.inf), kind="stable") if ok[i]]
    if hold_rank > K:
        keep = [i for i in order[:hold_rank] if held[i]][:K]
        pick = keep + [i for i in order if i not in keep][:K - len(keep)]
        pick.sort(key=lambda i: -scores[i])
    else:
        pick = order[:K]
    return np.array(pick + [-1] * (K - len(pick)), dtype=np.int64)


class AgentPolicy:
    """env.run에 꽂는 결정적 정책 (운용 추론 9.6절과 같은 결정 규칙).
    hold_rank > K면 보유 종목 유지 구간을 쓴다(hold_select) — 결정적 결정에만, 학습 샘플링에는 쓰지 않는다."""

    def __init__(self, net, builder, K, n_pad, device, hold_rank: int = 0):
        self.net, self.b, self.K, self.n_pad, self.dev = net, builder, K, n_pad, device
        self.hold_rank = int(hold_rank or 0)
        self.__name__ = "rl_ppo"

    @torch.no_grad()
    def __call__(self, view, env) -> dict:
        o = self.b.build(env)
        s, a_st, a_sp, _ = self.net(*to_batch([o], self.n_pad, self.dev))
        s = apply_mask(s, nosel_batch([o], self.n_pad, self.dev))
        if self.hold_rank > self.K:
            n = min(len(o.codes), s.shape[1])
            held = np.zeros(s.shape[1], bool)
            held[:n] = [c in env.state.hold for c in o.codes[:n]]
            sel = torch.from_numpy(hold_select(s[0].cpu().numpy(), held, self.K, self.hold_rank))[None].to(s.device)
            alpha = dir_alpha(a_st, a_sp, sel)
            w = alpha / alpha.sum(1, keepdim=True)
        else:
            sel, w, _ = sample_action(s, a_st, a_sp, self.K, deterministic=True)
        out = to_weights(o, sel[0].cpu().numpy(), w[0].cpu().numpy(), self.K)
        return self.b.post(env, out)


_ETF_BASE: dict = {}


def etf_baseline(panel, cfg, seed: float, period=VAL, every: int = 5) -> dict:
    """같은 환경·비용으로 'KODEX 200만 보유'를 돌린 성과 (검증 비교 기준, 캐시)."""
    key = (id(panel), period, every, int(seed))
    if key not in _ETF_BASE:
        _ETF_BASE[key] = metrics(run(PortfolioEnv(panel, cfg, seed_krw=seed), etf_only, period[0], period[1],
                                     rebalance=every))
    return _ETF_BASE[key]


def evaluate(net, builder, panel, cfg, K, n_pad, device, period=VAL, every: int = 5,
             etf_max: float | None = None, windows: list | None = None, hold_rank: int = 0) -> dict:
    """windows가 여러 개면 구간마다 평가해 합친다: 평균 = 구간 평균, 위험 조건·통과는 **모든 구간**에서."""
    net.eval()
    pol = AgentPolicy(net, builder, K, n_pad, device, hold_rank=hold_rank)
    wins = windows or [period]
    per_win = {}
    for w in wins:
        res = {}
        for seed in SEEDS:
            env = PortfolioEnv(panel, cfg, seed_krw=seed, etf_max=etf_max)
            m = metrics(run(env, pol, w[0], w[1], rebalance=every))
            if str(cfg["upper"].get("eval_benchmark", "")).startswith("kodex200"):
                m["vs_etf"] = m["excess"]                    # bench_ret = KODEX 200 총수익 그냥 보유
            else:
                m["vs_etf"] = m["cagr"] - etf_baseline(panel, cfg, seed, w, every)["cagr"]
            res[int(seed)] = m
        per_win[f"{w[0][:4]}-{w[1][:4]}"] = res
    net.train()
    allm = [m for res in per_win.values() for m in res.values()]
    ok = all(m["risk_ok"] for m in allm)
    win_vs = {k: float(np.mean([m["vs_etf"] for m in res.values()])) for k, res in per_win.items()}
    vs = float(np.mean(list(win_vs.values())))
    last = per_win[list(per_win)[-1]]
    return {"by_seed": last, "by_window": per_win, "win_vs_etf": win_vs, "risk_ok_all": ok,
            "excess_mean": float(np.mean([m["excess"] for m in allm])),
            "vs_etf_mean": vs, "gate_pass": bool(ok and min(win_vs.values()) > 0)}


# ── 학습 ────────────────────────────────────────────────
def deadline(until: str | None) -> float:
    if not until:
        return math.inf
    hh, mm = map(int, until.split(":"))
    now = datetime.now()
    d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if d <= now:
        d += timedelta(days=1)
    return d.timestamp()


# ── e7 학습 보조 (2026-11-19, 근거: docs/verify/14_ppo_lecture_review_2026-11-19.md) ──
def gae(r: list, v: list, done: list, last_v, gamma: float, lam: float, boot: list | None = None) -> list:
    """GAE(λ) 한 번 거꾸로 (강의 09 p25, ex022). 입력은 스텝별 [B] 텐서 목록.
    boot[t] = 에피소드가 **시간 제한**으로 끝난 칸의 마지막 상태 가치 V(s_T) (아니면 0).
    근거: 이 환경의 에피소드 끝(252일)은 시간 제한이지 진짜 종료가 아니다. 끝을 '가치 0'으로 두면
    1/(1−γ) ≈ 20결정(결정 5일) 안쪽 스텝들, 즉 에피소드 50결정 중 약 40%가 잘못된 목표를 받는다
    (ex022·023도 truncated를 done으로 쓰지만 거기서는 5~10%). boot를 주면 δ_T = r + γ·V(s_T) − V,
    GAE 누적은 여전히 에피소드 경계에서 끊는다(다음 칸은 새 에피소드)."""
    T = len(r)
    adv = [None] * T
    g = torch.zeros_like(r[0])
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else v[t + 1]
        nd = 1.0 - done[t]
        tail = boot[t] if boot is not None else 0.0
        delta = r[t] + gamma * (nv * nd + tail) - v[t]
        g = delta + gamma * lam * nd * g
        adv[t] = g
    return adv


def group_relative(rs: list[float], G: int) -> list[float]:
    """같은 시작일·같은 후보·같은 시드 금액으로 묶은 환경 G개 안에서, 각자의 보상 − **나머지** 평균 (leave-one-out).
    근거: 강의 09 p33 GRPO(같은 질문의 답끼리 비교해 Â를 만든다). 주식은 내 주문이 가격을 바꾸지 않으므로
    같은 날짜의 형제 환경은 시장·업종 운을 똑같이 겪는다 → 빼면 '무엇을 골랐나'의 차이만 남는다.
    나머지 평균은 내 행동과 독립(형제는 따로 샘플링)이라 정책 경사에 편향을 만들지 않는 기준선이다.
    rs 길이는 G의 배수, 연속한 G개가 한 묶음."""
    if G <= 1:
        return list(rs)
    out = []
    for k in range(0, len(rs), G):
        grp = rs[k:k + G]
        tot = sum(grp)
        out.extend(x - (tot - x) / (len(grp) - 1) for x in grp)
    return out


def rank_aux(s: torch.Tensor, lab: torch.Tensor, min_valid: int = 5) -> tuple[torch.Tensor, float | None]:
    """종목 점수 보조 손실 (2026-11-26 e8, 근거 docs/verify/20 2-1·24 3절 4번): ListNet(리스트와이즈 교차 엔트로피).
    s [B,N] 종목 점수(마스킹·빈 칸 −inf), lab [B,N] 다음 결정 구간 수익(로그, NaN = 라벨 없음).
    목표 분포 = softmax(행 안 표준화 라벨), 예측 = log_softmax(s) — 둘 다 유효 칸(점수·라벨 유한)만.
    근거: 가격은 행동과 무관 → 후보 모두의 결과를 안다(완전 정보). PPO는 포트폴리오 보상 1개만 쓰므로 결정당 신호 1 vs 200.
    반환: (손실, 행 평균 상관 = 점수와 라벨의 IC 진단)."""
    valid = torch.isfinite(s) & torch.isfinite(lab)
    n = valid.sum(1)
    rows = n >= min_valid
    if not bool(rows.any()):
        return s.new_zeros(()), None
    s, lab, valid, n = s[rows], lab[rows], valid[rows], n[rows].float()
    lab0 = torch.where(valid, lab, torch.zeros_like(lab))
    mu = lab0.sum(1, keepdim=True) / n[:, None]
    sd = (torch.where(valid, (lab0 - mu) ** 2, torch.zeros_like(lab0)).sum(1, keepdim=True) / n[:, None]).sqrt() + 1e-8
    z = torch.where(valid, (lab0 - mu) / sd, torch.full_like(lab0, -1e9))
    target = torch.softmax(z, dim=1)
    sv = torch.where(valid, s, torch.full_like(s, -1e9))
    logp = torch.log_softmax(sv, dim=1)
    loss = -(torch.where(valid, target * logp, torch.zeros_like(logp))).sum(1).mean()
    with torch.no_grad():
        s0 = torch.where(valid, s, torch.zeros_like(s))
        ms = s0.sum(1, keepdim=True) / n[:, None]
        ds = torch.where(valid, s0 - ms, torch.zeros_like(s0))
        dz = torch.where(valid, (lab0 - mu) / sd, torch.zeros_like(lab0))
        ic = ((ds * dz).sum(1) / ((ds.pow(2).sum(1).sqrt() * dz.pow(2).sum(1).sqrt()) + 1e-8)).mean().item()
    return loss, ic


def fwd_labels(panel, env, codes: list[str], H: int) -> np.ndarray:
    """결정일 t의 다음 결정 구간 라벨: log(px[t+1+H] / px[t+1]) — 집행(t+1)부터 다음 결정 집행까지.
    **에피소드 끝(env.end_t)을 넘으면 NaN** → 에피소드는 검증 구간과 겹치지 않고 학습 끝 안에서 끝나므로
    라벨도 학습 끝·검증 구간을 넘지 않는다(미래 정보 차단, test_e8). px = 학습에 쓰는 패널(배당 포함 설정이면 총수익)."""
    t = env.state.t
    out = np.full(len(codes), np.nan, np.float32)
    t0, t1 = t + 1, t + 1 + H
    if t1 > env.end_t:
        return out
    px = panel.a["px"]
    for j, c in enumerate(codes):
        i = panel.col.get(c)
        if i is None:
            continue
        a, b = px[t0, i], px[t1, i]
        if a > 0 and b > 0 and np.isfinite(a) and np.isfinite(b):
            out[j] = math.log(b / a)
    return out


class ReturnNorm:
    """보상 ÷ (할인 누적 보상의 이동 표준편차) — SB3 VecNormalize(norm_reward)와 같은 방식.
    근거: 강의 실습은 보상을 줄여 넣는다(ex022 r/100, ex023 r/10)·actor/critic 층 공유(강의 09 p26).
    이 프로젝트는 보상 ×100에 가치 헤드가 인코더·attention을 공유한다(net.py) → 가치 손실 기울기가
    정규화된 정책 기울기보다 클 것으로 추정(로그 g_pg·g_v로 확인). 평균은 빼지 않는다(보상 부호 유지)."""

    def __init__(self, n_env: int, gamma: float, state: dict | None = None):
        self.gamma = gamma
        self.ret = np.zeros(n_env)
        st = state or {}
        self.count, self.mean, self.var = st.get("count", 1e-4), st.get("mean", 0.0), st.get("var", 1.0)

    def __call__(self, rs: list[float], dones: list[bool]) -> list[float]:
        self.ret = self.ret * self.gamma + np.asarray(rs, float)
        x = self.ret
        bm, bv, bc = float(x.mean()), float(x.var()), len(x)
        d, tot = bm - self.mean, self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot
        self.ret[np.asarray(dones, bool)] = 0.0
        sd = math.sqrt(self.var + 1e-8)
        return [r / sd for r in rs]

    def state(self) -> dict:
        return {"count": self.count, "mean": self.mean, "var": self.var}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    ap.add_argument("--until", help="HH:MM 에 저장하고 멈춤 (야간 학습)")
    ap.add_argument("--updates", type=int, default=10**9)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--rollout", type=int, default=128, help="환경당 결정 수 (총 = envs × rollout)")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--n-max", type=int, default=200)
    ap.add_argument("--cand", default="tv20", choices=["tv20", "mcap"],
                    help="후보 순서: tv20 = 20일 거래대금(기본), mcap = 시가총액(r10, 2016-04 전은 거래대금)")
    ap.add_argument("--lambda-down", type=float, default=0.1, help="하락 벌점 (위험 조건을 만족하는 가장 작은 값을 고른다, 2.3절)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--decide-every", type=int, default=5, help="결정 주기(거래일). 사이에는 방패·손절만")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feats", default="v1", choices=["v1", "v2", "v3"], help="v2 = 공시(G7)·재무(G6) 추가, v3 = 재검증 3단계 정리 세트 (새 run 필요)")
    ap.add_argument("--val-scheme", default="2win_tr", choices=["1win", "2win", "2win_tr", "wf"],
                    help="2win = 2019-20을 학습에서 빼고 2023-24와 함께 검증 (2026-11-09 과적합 대책)")
    ap.add_argument("--subset", type=float, default=0.7, help="학습 에피소드마다 보이는 후보 비율 (1이면 끔, 7.5절)")
    ap.add_argument("--noise", type=float, default=0.02, help="학습 때 특성 순위에 더하는 잡음 표준편차 (7.5절)")
    ap.add_argument("--patience", type=int, default=300, help="검증 평가 이 횟수 동안 best가 안 나오면 멈춤(조기 종료)")
    ap.add_argument("--smooth", type=int, default=3, help="best는 최근 n번 평가 점수 평균으로 고른다 (운 좋은 한 번 방지)")
    ap.add_argument("--stock-ctx", type=int, default=None,
                    help="1 = 종목 점수에 시장 정보를 더함(옛 방식) / 0 = 종목 특성만 (기본 configs upper.action.stock_ctx)")
    ap.add_argument("--reward-bench", default=None, choices=["kodex200", "kospi200"],
                    help="보상 비교 기준 (기본 configs upper.reward.benchmark)")
    ap.add_argument("--gen", type=int, default=3, help="모델 세대 (rl.agent.select가 옛 세대 고정 모델을 교체할 때 씀)")
    ap.add_argument("--total-return", type=int, default=None,
                    help="1 = 종목 현금배당 포함 수익으로 학습(재검증 4단계). 기본 configs upper.total_return")
    # 재검증 5·6단계 실험 옵션 (이어 학습 때는 그 run이 시작된 값을 그대로 쓴다)
    ap.add_argument("--ladder", default=None, choices=["current", "relaxed", "none"], help="낙폭 사다리 변형")
    ap.add_argument("--turnover-pen", type=float, default=None, help="보상에서 회전율(거래액/평가액) × 이 값을 뺀다")
    ap.add_argument("--train-end", default=None, help="학습 구간 끝 (걷기식 검증). 기본 2022-12-31")
    ap.add_argument("--wf-val", default=None, help="걷기식 검증 구간 'YYYY-MM-DD:YYYY-MM-DD' (val_scheme=wf)")
    ap.add_argument("--algo", default=None, choices=["ppo", "a2c"], help="a2c = 갱신 1회·clip 없음 (2단계 비교)")
    ap.add_argument("--trail-k", default=None, help="트레일링 손절 ATR 배수 'base,gain10,gain30' (예: 4,4.5,5). 기본 configs")
    ap.add_argument("--kl-check", default=None, choices=["epoch", "minibatch"],
                    help="KL 과대 검사 시점. minibatch(새 run 기본) = 미니배치마다 KL > 1.5×목표면 이번 업데이트 중단 / "
                         "epoch = 옛 방식(epoch를 다 돈 뒤 평균). 이어 학습은 그 run이 시작된 값(없으면 epoch)")
    ap.add_argument("--target-kl", type=float, default=0.03, help="KL 목표 (넘으면 이번 업데이트 중단)")
    ap.add_argument("--prior", type=int, default=None,
                    help="1 = 종목 점수에 팩터 기본 점수를 깔고 RL은 보정만(방법 B, rl.agent.prior). 기본 configs upper.action.prior")
    ap.add_argument("--prior-scale", type=float, default=None, help="기본 점수 배율(로짓, 기본 configs 또는 2.0)")
    ap.add_argument("--resid-cap", type=float, default=None, help="RL 보정 상한 ±(로짓, 기본 configs 또는 2.0)")
    ap.add_argument("--hold-rank", type=int, default=None,
                    help="검증 평가에 쓰는 보유 종목 유지 구간 (기본 configs upper.action.hold_rank, 0 = 끔)")
    ap.add_argument("--etf-max", type=float, default=None,
                    help="정책 출력 ETF 상한 (기본 configs upper.action.etf_max). 음수면 상한 없음(옛 v1)")
    # e7 (2026-11-19, 근거: docs/verify/14_ppo_lecture_review_2026-11-19.md). 기본은 모두 끔 = 예전 그대로
    ap.add_argument("--rew-norm", type=int, default=None, help="1 = 보상을 할인 누적 보상 표준편차로 나눔(×100 대신, ReturnNorm)")
    ap.add_argument("--trunc-boot", type=int, default=None, help="1 = 252일 시간 제한 끝에서 V(s_T)로 이어 붙임(gae boot)")
    ap.add_argument("--group", type=int, default=None, help="G = 환경 G개씩 같은 시작일·후보·시드 금액, 보상은 형제 대비(group_relative)")
    ap.add_argument("--down-rel", type=int, default=None, help="1 = 하락 벌점을 '내 수익 < 0'이 아니라 'KODEX 200보다 못한 날'에")
    # r6 (2026-11-19, 근거: docs/verify/16·17). 기본은 끔 = 예전 그대로
    ap.add_argument("--afford", type=int, default=None, help="1 = 관측에 1주 가격/평가액·ADV 상한 특성 (r7 A)")
    ap.add_argument("--min-lot", type=int, default=None, help="새 종목 비중을 최소 주문(1주 이상)까지 올림 (r7 B): 1 = ETF에서, 2 = ETF·단기채·현금에서, 3 = 반올림(절반 미만은 KODEX 200으로, r8)")
    # r8 (2026-11-24 사용자 결정: ETF 상한 30% 해제, KODEX 200 코어 + RL 기울이기, docs/verify/22)
    ap.add_argument("--active-max", type=float, default=None, help="종목 비중 합 상한(넘친 몫은 KODEX 200으로). 기본 없음")
    ap.add_argument("--reserve-max", type=float, default=None, help="단기채+현금 합 상한(넘친 몫은 KODEX 200으로, r9). 기본 없음")
    ap.add_argument("--etf-bias", type=float, default=None, help="시작점 ETF α 바이어스 (기본 configs etf_alpha_bias)")
    ap.add_argument("--stock-bias", type=float, default=None, help="시작점 종목 α 바이어스 (기본 configs stock_alpha_bias)")
    ap.add_argument("--mask", type=int, default=None, help="1 = 살 수 없는 종목을 선택 후보에서 제외(행동 마스킹, ObsBuilder.infeasible)")
    ap.add_argument("--kappa-mode", default=None, choices=["all", "safety"],
                    help="safety = κ 벌점을 종목·업종·ETF 상한 초과(정책이 피할 수 있는 것)에만. all = 예전(집행 제약 포함)")
    # e8 (2026-11-26, 근거 docs/verify/24): 기본 끔
    ap.add_argument("--aux-rank", type=float, default=None,
                    help="종목 점수 보조 손실 가중치(ListNet, 다음 결정 구간 수익 순위). 0 = 끔")
    ap.add_argument("--stall-at", type=int, default=0,
                    help="이 업데이트까지 best가 --stall-best 이하에 머물면 멈춤(사전 기록 판정 2 실패 확정). 0 = 끔. 이어 학습은 명령 값")
    ap.add_argument("--stall-best", type=int, default=150, help="--stall-at 기준 best update (22번 3절 판정 2)")
    # 알고리즘 비교 (2026-12-09, 제출 검토: 강의 09 p22 'No clipping or penalty' 재현). 0 = 비율 자르기 없음
    ap.add_argument("--clip-eps", type=float, default=None, help="PPO clip ε (기본 0.2, 0 = clip 없음)")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    act = cfg["upper"]["action"]
    if a.etf_max is None:
        a.etf_max = act.get("etf_max")
    elif a.etf_max < 0:
        a.etf_max = None
    paths = resolve_paths(cfg).ensure()
    out = paths.models / "upper_ppo" / a.run
    out.mkdir(parents=True, exist_ok=True)
    t_end = deadline(a.until)
    if (out / "last.pt").exists():                      # 이어 학습: 그 run이 시작된 설정을 그대로 쓴다
        old = torch.load(out / "last.pt", map_location="cpu").get("args") or {}
        a.stock_ctx = int(old.get("stock_ctx", 1))
        a.reward_bench = old.get("reward_bench", "kospi200")
        a.gen = int(old.get("gen", 2))
        a.kl_check = old.get("kl_check") or "epoch"           # 2026-11-11 전에 시작한 run은 옛 검사 그대로
        a.target_kl = float(old.get("target_kl") or 0.03)
        a.prior = int(old.get("prior") or 0)                    # 2026-11-12 전에 시작한 run은 기본 점수 없음
        a.prior_scale, a.resid_cap = old.get("prior_scale"), old.get("resid_cap")
        a.prior_beta = old.get("prior_beta")
        for k in ("ladder", "turnover_pen", "train_end", "wf_val", "algo", "total_return", "val_scheme", "feats", "K",
                  "trail_k", "rew_norm", "trunc_boot", "group", "down_rel", "mask", "kappa_mode", "patience",
                  "afford", "min_lot", "active_max", "reserve_max", "etf_bias", "stock_bias", "aux_rank", "cand", "clip_eps"):
            if k in old and old[k] is not None:
                setattr(a, k, old[k])
        if "etf_max" in old:                                    # None(상한 없음, r8)도 그대로 — 설정 파일이 바뀌어도 run은 시작 값
            a.etf_max = old["etf_max"]
        for k in ("rew_norm", "trunc_boot", "group", "down_rel", "mask", "afford", "min_lot"):   # 그 전에 시작한 run = 끔
            if k not in old:
                setattr(a, k, 0)
        if "kappa_mode" not in old:
            a.kappa_mode = "all"
    if a.stock_ctx is None:
        a.stock_ctx = int(bool(act.get("stock_ctx", False)))
    a.kl_check = a.kl_check or "minibatch"
    if a.prior is None:
        a.prior = int(bool(act.get("prior", False)))
    a.prior_scale = float(a.prior_scale or act.get("prior_scale", 2.0))
    a.resid_cap = float(a.resid_cap or act.get("resid_cap", 2.0))
    if a.hold_rank is None:
        a.hold_rank = int(act.get("hold_rank", 0) or 0)
    if a.reward_bench is None:
        a.reward_bench = cfg["upper"]["reward"].get("benchmark", "kospi200")

    a.ladder = a.ladder or "current"
    a.turnover_pen = float(a.turnover_pen or 0.0)
    a.train_end = a.train_end or TRAIN[1]
    a.algo = a.algo or "ppo"
    a.rew_norm, a.trunc_boot, a.down_rel = int(a.rew_norm or 0), int(a.trunc_boot or 0), int(a.down_rel or 0)
    a.mask, a.kappa_mode = int(a.mask or 0), a.kappa_mode or "all"
    a.afford, a.min_lot = int(a.afford or 0), int(a.min_lot or 0)
    a.aux_rank = float(a.aux_rank or 0.0)
    if a.afford and a.prior:
        raise SystemExit("--afford와 --prior는 같이 쓸 수 없음 (prior_beta 길이가 특성 수와 달라짐)")
    a.group = max(1, int(a.group or 1))
    if a.envs % a.group:
        raise SystemExit(f"--envs {a.envs}는 --group {a.group}의 배수여야 합니다")
    if a.ladder != "current":
        import copy
        cfg = copy.deepcopy(cfg)
        cfg["shield"]["ladder"] = LADDERS[a.ladder]
    if a.trail_k:
        import copy
        cfg = copy.deepcopy(cfg)
        kb, k10, k30 = (float(x) for x in str(a.trail_k).split(","))
        cfg["shield"]["trailing_atr"].update(base=kb, gain10=k10, gain30=k30)
    if a.wf_val:
        a.val_scheme = "wf"
    t0 = time.time()
    if a.total_return is None:
        a.total_return = int(bool(cfg["upper"].get("total_return", False)))
    panel = Panel.load(paths.data / "panel", extra=EXTRA, total_return=bool(a.total_return))
    builder = ObsBuilder(panel, n_max=a.n_max, train_end=a.train_end, feats=a.feats)
    print(f"패널·관측 준비 {time.time() - t0:.0f}s · 장치 {dev}", flush=True)
    n_pad = a.n_max + 16
    if a.prior and not getattr(a, "prior_beta", None):
        a.prior_beta = prior_beta(builder.feats)               # 체크포인트에 그대로 저장(나중에 PRIOR_IC가 바뀌어도 고정)
    if not a.prior:
        a.prior_beta = None
    net = build_net(builder, vars(a), etf_bias=act["etf_alpha_bias"],
                    stock_bias=act.get("stock_alpha_bias", -2.0)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    state = {"update": 0, "best": -math.inf, "steps": 0}
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        print(f"이어서 학습: update {state['update']} · 누적 {state['steps']:,}스텝", flush=True)
    if state.get("stopped"):
        print(f"조기 종료된 run입니다 ({state['stopped']}) — 학습하지 않음", flush=True)
        return
    state.setdefault("since_best", 0)
    if "best_update" not in state and (out / "best.pt").exists():   # 2026-11-26 전에 시작한 run
        state["best_update"] = int(torch.load(out / "best.pt", map_location="cpu").get("update") or 0)
    state.setdefault("recent", [])
    windows = [tuple(a.wf_val.split(":"))] if a.wf_val else VAL_WINDOWS[a.val_scheme]

    dates = panel.dates
    gamma, lam, clip, ent_c, vf_c, ep_len, scale = 0.99 ** a.decide_every, 0.9, 0.2, 0.005, 0.5, 252, 100.0
    lo = dates.searchsorted(np.datetime64(TRAIN[0]))
    hi = dates.searchsorted(np.datetime64(a.train_end), side="right") - 253
    # 에피소드(252일)가 검증 구간과 겹치지 않는 시작점만 (2win이면 2019-20 제외)
    blocked = [(dates.searchsorted(np.datetime64(w[0])), dates.searchsorted(np.datetime64(w[1]), side="right"))
               for w in windows if w[0] < a.train_end]
    starts = [t for t in range(lo, hi + 1) if all(t + ep_len + 1 <= b0 or t >= b1 for b0, b1 in blocked)]

    def new_env(t=None, seed=None, visible=None):
        e = PortfolioEnv(panel, cfg, seed_krw=seed or random.choice(SEEDS), lambda_down=a.lambda_down, etf_max=a.etf_max,
                         reward_bench=a.reward_bench, turnover_pen=a.turnover_pen, down_rel=bool(a.down_rel),
                         kappa_mode=a.kappa_mode)
        t = random.choice(starts) if t is None else t
        e.reset(dates[t], dates[t + ep_len])
        if visible is not None:
            e.visible = visible
        elif a.subset < 1.0:                                    # 증강: 이 에피소드에서 보이는 종목 (7.5절)
            e.visible = set(np.flatnonzero(np.random.rand(len(panel.codes)) < a.subset).tolist())
        return e

    def new_group():
        """--group G: 같은 시작일·시드 금액·보이는 종목으로 G개 (group_relative 근거 참고). G = 1이면 예전 그대로."""
        if a.group == 1:
            return [new_env()]
        t, seed = random.choice(starts), random.choice(SEEDS)
        vis = set(np.flatnonzero(np.random.rand(len(panel.codes)) < a.subset).tolist()) if a.subset < 1.0 else None
        return [new_env(t, seed, vis) for _ in range(a.group)]

    envs = [e for _ in range(a.envs // a.group) for e in new_group()]
    rnorm = ReturnNorm(len(envs), gamma, state.get("rew_norm")) if a.rew_norm else None
    shared = [p_ for n_, p_ in net.named_parameters() if n_.split(".")[0] in ("enc", "ctx", "att")]
    reg = {"run": a.run, "start": datetime.now().isoformat(timespec="seconds"), "args": vars(a)}
    while state["update"] < a.updates and time.time() < t_end:
        tu = time.time()
        buf = {k: [] for k in ("X", "H", "M", "G", "pad", "nosel", "sel", "w", "lp", "lpp", "v", "r", "done", "boot", "lab")}
        act_w = []                                               # 결정일 실행 비중 중 종목 몫(적극 비중, 24번 3절 3번)
        ep_rets, cur = [], [0.0] * len(envs)
        ep_pure, cur_p = [], [0.0] * len(envs)
        raw_r = []
        net.eval()
        for _ in range(a.rollout):
            obs = [ObsBuilder.build(builder, e) for e in envs]
            X, H, M, G, pad = to_batch(obs, n_pad, dev)
            ns = nosel_batch(obs, n_pad, dev)
            if ns is None:
                ns = torch.zeros_like(pad)
            if a.noise > 0:                                     # 증강: 순위 잡음 (결측 플래그 채널은 그대로)
                X[..., :-1] = (X[..., :-1] + a.noise * torch.randn_like(X[..., :-1])).clamp(0.0, 1.0)
            with torch.no_grad():
                s, a_st, a_sp, v = net(X, H, M, G, pad)
                s = apply_mask(s, ns)
                sel, w, _ = sample_action(s, a_st, a_sp, a.K)
                lp, _ = logprob(s, a_st, a_sp, sel, w)
                lpp = pl_logprob(s, sel)                        # KL을 종목 선택 / 비중으로 나눠 기록(진단)
            sel_np, w_np = sel.cpu().numpy(), w.cpu().numpy()
            rews, dn = [], []
            if a.aux_rank > 0:                                   # 라벨은 step 전(결정일 t) 기준
                lab = np.full((len(envs), n_pad), np.nan, np.float32)
                for b, e in enumerate(envs):
                    m_ = min(len(obs[b].codes), n_pad)
                    lab[b, :m_] = fwd_labels(panel, e, obs[b].codes[:m_], a.decide_every)
                buf["lab"].append(torch.from_numpy(lab).to(dev))
            for b, e in enumerate(envs):
                wt = to_weights(obs[b], sel_np[b], w_np[b], a.K)
                info = e.step(builder.post(e, wt))
                act_w.append(sum(v for k, v in info.weights.items() if k not in SPECIAL))
                rew = info.reward
                pure = math.log(1 + info.ret) - math.log(1 + info.bench_ret)
                for _ in range(a.decide_every - 1):              # 결정 사이: 현재 비중 유지(방패·손절만)
                    if e.done:
                        break
                    i2 = e.step(e.hold_target(), hold=True)
                    rew += i2.reward
                    pure += math.log(1 + i2.ret) - math.log(1 + i2.bench_ret)
                cur_p[b] += pure
                cur[b] += rew
                rews.append(rew); dn.append(e.done)
            raw_r.extend(rews)
            rs = group_relative(rews, a.group)                   # G = 1이면 그대로
            rs = rnorm(rs, dn) if rnorm else [r * scale for r in rs]
            boot = [0.0] * len(envs)
            if a.trunc_boot and any(dn):                         # 시간 제한 끝: 마지막 상태 가치로 이어 붙임 (gae 근거)
                idx = [b for b, d in enumerate(dn) if d]
                with torch.no_grad():
                    vT = net(*to_batch([builder.build(envs[b]) for b in idx], n_pad, dev))[3]
                for k_, b in enumerate(idx):
                    boot[b] = float(vT[k_])
            for b, d in enumerate(dn):
                if d:
                    ep_rets.append(cur[b]); cur[b] = 0.0
                    ep_pure.append(cur_p[b]); cur_p[b] = 0.0
            for g0 in range(0, len(envs), a.group):              # 묶음은 같은 날 끝나므로 묶음 단위로 새로
                if dn[g0]:
                    envs[g0:g0 + a.group] = new_group()
            for k, x in (("X", X), ("H", H), ("M", M), ("G", G), ("pad", pad), ("nosel", ns), ("sel", sel), ("w", w), ("lp", lp),
                         ("lpp", lpp), ("v", v)):
                buf[k].append(x)
            buf["r"].append(torch.tensor(rs, device=dev, dtype=torch.float32))
            buf["done"].append(torch.tensor(dn, device=dev, dtype=torch.float32))
            buf["boot"].append(torch.tensor(boot, device=dev, dtype=torch.float32))
        with torch.no_grad():
            obs = [builder.build(e) for e in envs]
            last_v = net(*to_batch(obs, n_pad, dev))[3]
        adv = gae(buf["r"], buf["v"], buf["done"], last_v, gamma, lam, buf["boot"] if a.trunc_boot else None)
        cat = lambda k: torch.cat(buf[k], 0)
        data = {k: cat(k) for k in ("X", "H", "M", "G", "pad", "nosel", "sel", "w", "lp", "lpp", "v")}
        A = torch.cat(adv, 0)
        Rt = A + data["v"]
        A = (A - A.mean()) / (A.std() + 1e-8)
        net.train()
        n = A.shape[0]
        kls, kls_sel, vls, ents = [], [], [], []
        g_pg = g_v = None
        eps = clip if a.clip_eps is None else (a.clip_eps if a.clip_eps > 0 else 1e6)   # 0 = clip 없음
        n_epochs, clip_ = (1, 1e6) if a.algo == "a2c" else (10, eps)      # a2c: 한 번 갱신, 비율 자르기 없음
        kl_stop = False
        for _ in range(n_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, 256):
                j = perm[i:i + 256]
                s, a_st, a_sp, v = net(data["X"][j], data["H"][j], data["M"][j], data["G"][j], data["pad"][j])
                s = apply_mask(s, data["nosel"][j])
                lp, ent = logprob(s, a_st, a_sp, data["sel"][j], data["w"][j])
                ratio = torch.exp(lp - data["lp"][j])
                pg = -torch.min(ratio * A[j], ratio.clamp(1 - clip_, 1 + clip_) * A[j]).mean()
                vl = (v - Rt[j]).pow(2).mean()
                loss = pg + vf_c * vl - ent_c * ent.mean()
                if g_pg is None and shared:
                    # 진단(14번 문서 ①): 공유층(enc·ctx·att)에 들어오는 정책 / 가치 손실 기울기 크기. g_v ≫ g_pg면
                    # 노름 자르기(0.5) 뒤 정책 갱신이 거의 안 남는다
                    gp = torch.autograd.grad(pg, shared, retain_graph=True, allow_unused=True)
                    gv = torch.autograd.grad(vf_c * vl, shared, retain_graph=True, allow_unused=True)
                    norm = lambda gs: float(torch.sqrt(sum((x * x).sum() for x in gs if x is not None)))
                    g_pg, g_v = norm(gp), norm(gv)
                kls.append((data["lp"][j] - lp).mean().item()); vls.append(vl.item()); ents.append(ent.mean().item())
                with torch.no_grad():
                    kls_sel.append((data["lpp"][j] - pl_logprob(s, data["sel"][j])).mean().item())
                if a.kl_check == "minibatch" and a.algo != "a2c":
                    # 이 미니배치로 지금 정책과 수집 정책의 KL을 추정해, 이미 많이 움직였으면 갱신하지 않고 멈춘다.
                    # 옛 epoch 검사는 첫 epoch를 다 돈 뒤라 이미 목표를 넘었다(재검증 5단계: 후반 KL 0.04~0.07)
                    with torch.no_grad():
                        lr_ = lp.detach() - data["lp"][j]
                        kl_now = ((lr_.exp() - 1) - lr_).mean().item()
                    if kl_now > 1.5 * a.target_kl:
                        kl_stop = True
                        break
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            if kl_stop or (a.kl_check != "minibatch" and np.mean(kls[-max(1, n // 256):]) > a.target_kl):
                break                                              # KL 과대 → 이번 업데이트 조기 종료
        aux_l, aux_ic = [], []
        if a.aux_rank > 0 and buf["lab"]:
            # PPO 미니배치 안에 넣지 않고 따로: KL 조기 중단이 거의 매번 1~2 미니배치에서 걸려(21번 2절) 보조 손실이 굶는다.
            # 보조 과제는 지도 학습이라 신뢰 구간이 필요 없고, 다음 롤아웃은 바뀐 정책으로 다시 모은다(on-policy 유지)
            lab_all = torch.cat(buf["lab"], 0)
            for i in range(0, n, 256):
                j = torch.arange(i, min(i + 256, n), device=dev)
                s, _, _, _ = net(data["X"][j], data["H"][j], data["M"][j], data["G"][j], data["pad"][j])
                s = apply_mask(s, data["nosel"][j])
                la, ic = rank_aux(s, lab_all[j])
                if ic is None:
                    continue
                opt.zero_grad(); (a.aux_rank * la).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                aux_l.append(la.item()); aux_ic.append(ic)
        state["update"] += 1
        state["steps"] += n
        if rnorm:
            state["rew_norm"] = rnorm.state()
        row = {"update": state["update"], "steps": state["steps"], "ep_reward": float(np.mean(ep_rets)) if ep_rets else None,
               "ep_excess_log": float(np.mean(ep_pure)) if ep_pure else None,
               "vloss": float(np.mean(vls)), "entropy": float(np.mean(ents)), "kl": float(np.mean(kls)), "kl_stop": kl_stop, "mb_steps": len(kls) - int(kl_stop),
               # 진단 (2026-11-19, 14번 문서): kl_sel = KL 중 종목 선택 몫(나머지 = 비중), g_pg/g_v = 공유층 기울기 크기,
               # ret_std = 가치 목표 표준편차, r_raw_std = 결정당 원래 보상(×100 전) 표준편차, conc = Dirichlet 집중도
               "kl_sel": float(np.mean(kls_sel)), "g_pg": g_pg, "g_v": g_v, "ret_std": float(Rt.std()),
               "r_raw_std": float(np.std(raw_r)), "conc": float(net.log_conc.detach().exp()) if hasattr(net, "log_conc") else None,
               # 24번 3절 3번: 적극 비중(결정일 실행 비중 중 종목 합). 학습 끝에 0으로 가면 'KODEX로 수렴', 유지되면 '종목을 고름'
               "act_share": float(np.mean(act_w)) if act_w else None,
               "aux_loss": float(np.mean(aux_l)) if aux_l else None, "aux_ic": float(np.mean(aux_ic)) if aux_ic else None,
               "sec": round(time.time() - tu, 1)}
        if state["update"] % a.eval_every == 0:
            ev = evaluate(net, builder, panel, cfg, a.K, n_pad, dev, every=a.decide_every, etf_max=a.etf_max,
                          windows=windows, hold_rank=a.hold_rank)
            row["val_windows"] = {k: round(v, 4) for k, v in ev["win_vs_etf"].items()}
            row["val_excess_mean"] = ev["excess_mean"]
            row["val_vs_etf_mean"] = ev["vs_etf_mean"]
            row["val_risk_ok_all"] = ev["risk_ok_all"]
            row["val_gate_pass"] = ev["gate_pass"]
            row["val"] = {s: {k: round(float(m[k]), 4) for k in ("cagr", "excess", "vs_etf", "vol", "mdd", "avg_stocks", "stock_w", "te")
                              if k in m}
                          for s, m in ev["by_seed"].items()}
            # 비교 기준은 KODEX 200만 보유. 위험 조건 실패는 크게 깎는다
            raw_score = min(ev["win_vs_etf"].values()) if ev["risk_ok_all"] else min(ev["win_vs_etf"].values()) - 1.0
            state["recent"] = (state["recent"] + [raw_score])[-a.smooth:]
            score = float(np.mean(state["recent"]))              # 최근 n번 평균 — 한 번 운 좋게 튄 점수로 고르지 않는다
            row["val_score_smoothed"] = round(score, 4)
            if len(state["recent"]) >= a.smooth and score > state["best"]:
                state["best"] = score
                state["since_best"] = 0
                torch.save({"net": net.state_dict(), "args": vars(a), "update": state["update"], "eval": row}, out / "best.pt")
                state["best_update"] = state["update"]
                row["best"] = True
            else:
                state["since_best"] += 1
                if state["since_best"] >= a.patience:
                    state["stopped"] = f"update {state['update']}: 검증 {a.patience}회 개선 없음"
                    row["early_stop"] = state["stopped"]
            # 사전 기록 판정 2(22번 3절: best가 update 150 뒤)가 이미 실패로 정해졌으면 멈춘다(24번 3절 2번).
            # r8은 best u10 뒤 3,000 업데이트(밤 하나)를 더 썼다 → 그 GPU를 다른 시도에
            if (a.stall_at and not state.get("stopped") and state["update"] >= a.stall_at
                    and state.get("best_update", 0) <= a.stall_best):
                state["stopped"] = f"update {state['update']}: best u{state.get('best_update', 0)} ≤ {a.stall_best} (판정 2 실패)"
                row["early_stop"] = state["stopped"]
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "state": state, "args": vars(a)}, out / "last.pt")
        if state.get("stopped"):
            print("조기 종료:", state["stopped"], flush=True)
            break
    reg.update(end=datetime.now().isoformat(timespec="seconds"), state=state)
    with open(paths.experiments / "registry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(reg, ensure_ascii=False, default=str) + "\n")
    print("종료:", json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
