"""관측 텐서 (설계서 7.2절, v1 단순화: 윈도우 L=1 — ret_1/5/10/20·모멘텀 특성이 과거를 이미 담는다).

X  [N, F+1]  후보 종목 횡단면 순위(0~1) + 결측 플래그. 후보 = 그날 유니버스 중 20일 거래대금 상위 N + 보유 종목
H  [N, 5]    현재 비중, 보유일수/60, 미실현 손익, 최고가 대비 하락, 쿨다운
G  [10]      현금 비중, 고점 대비 낙폭, 단계 원핫(5), 노출 상한, 20일 계좌 변동성, 시드(로그, 정규화)
M  [K]       시장 특성 (학습 구간 평균·표준편차로 표준화, ±5 클립)
모든 값은 t일까지의 데이터만 쓴다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rl.common import BOND, CASH, ETF, SPECIAL
from rl.shield.ladder import exposure_cap

STOCK_FEATS = ["ret_1", "ret_5", "ret_10", "ret_20", "mom_12_1", "mom_6_1", "ma20_gap", "ma60_gap", "ma120_gap",
               "vol_10", "vol_20", "ivol_60", "illiq_20", "vratio_20", "tv_20", "rs_20",
               "frgn_int_1", "frgn_int_5", "frgn_int_20", "orgn_int_1", "orgn_int_5", "orgn_int_20", "inst_part_20"]
G7_FEATS = ["disc_good_20", "disc_bad_20", "disc_severe_60", "disc_any_20"]
G6_FEATS = ["fin_roe", "fin_opm", "fin_sales_yoy", "fin_debt"]
# v3 (재검증 3단계 1차 제안): 중복·무신호 특성 제거 + 재무·공시 — 기간 내내 IC 부호가 유지되는 것 위주
V3_FEATS = ["vol_20", "ivol_60", "inst_part_20", "illiq_20", "tv_20", "ret_5", "ret_20", "ma60_gap", "ma120_gap",
            "mom_12_1", "fin_roe", "fin_opm", "fin_sales_yoy", "disc_bad_20", "disc_good_20"]
FEATSETS = {"v1": STOCK_FEATS, "v2": STOCK_FEATS + G7_FEATS + G6_FEATS, "v3": V3_FEATS}   # 체크포인트 args["feats"]로 고정
N_H, N_G = 5, 10
N_AFFORD = 2                 # r7 A: 1주 가격/평가액, ADV 상한/종목 상한


@dataclass
class Obs:
    codes: list[str]
    X: np.ndarray        # [N, F+1] float32
    H: np.ndarray        # [N, N_H]
    G: np.ndarray        # [N_G]
    M: np.ndarray        # [K]
    nosel: np.ndarray | None = None   # [N] bool, True = 이번 결정에 새로 고를 수 없음 (r6 행동 마스킹, 끄면 None)


class ObsBuilder:
    """패널에서 순위 텐서를 한 번 만들어 두고, 날짜마다 잘라 쓴다."""

    def __init__(self, panel, n_max: int = 300, train_end: str = "2022-12-31", feats: str = "v1"):
        self.p, self.n_max = panel, n_max
        self.feats = FEATSETS[feats]
        uni = panel.f["universe"].fillna(False).astype(bool)
        self.uni = uni.to_numpy()
        ranks = []
        for name in self.feats:
            x = panel.f[name].where(uni)
            n = x.notna().sum(axis=1)
            r = x.rank(axis=1, method="average").sub(1).div((n - 1).where(n > 1), axis=0)
            ranks.append(r.to_numpy(dtype=np.float32))
        self.R = np.stack(ranks, axis=-1)                        # [T, C, F] (NaN = 결측/후보 아님)
        self.cand = None
        self.set_cand("tv20")
        m = panel.market.drop(columns=["kospi200"], errors="ignore")
        tr = m.loc[:train_end]
        self.m_mu, self.m_sd = tr.mean(), tr.std().replace(0, 1.0)
        self.M = ((m - self.m_mu) / self.m_sd).clip(-5, 5).fillna(0.0).to_numpy(dtype=np.float32)
        self.n_market = self.M.shape[1]
        self.mask = False            # r6 행동 마스킹 — build_net이 체크포인트 args["mask"]로 켠다
        self.afford = False          # r7 A: 관측에 '살 수 있나' 특성 2개 (build_net이 args["afford"]로)
        self.min_lot = 0             # r7 B: 새로 고른 종목 비중을 최소 주문(1주 이상)까지 올림 (args["min_lot"]: 1 = ETF에서, 2 = ETF·단기채·현금에서, 3 = 반올림)
        self.reserve_max = None      # r9: 단기채 + 현금 합 상한. 넘친 몫은 KODEX 200으로 (r8은 시장에서 빠지는 쪽으로 학습됨)
        self.active_max = None       # r8 (KODEX 200 코어 + RL 기울이기, docs/verify/22): 종목 합 상한. 넘친 몫은 KODEX 200으로

    MCAP_COVER = 0.5             # r10: 그날 유니버스의 절반 이상이 시가총액을 알 때만 시가총액 순 (2016-04 전 = 거래대금 순)

    def set_cand(self, mode: str = "tv20") -> None:
        """후보 순서 (위에서 n_max개). tv20 = 20일 거래대금(r9까지). mcap = 시가총액(r10, 2026-12-01 —
        r9 best가 종목을 거의 안 담음: 거래대금 상위엔 KODEX에 뒤지는 중소형이 섞임, 27·28번).
        시가총액이 없는 종목(공시 자료 빈 곳 — 삼성전자 2015 사업연도 등)은 거래대금 × 그날 (시총/거래대금) 중앙값으로 채운다:
        날마다 기준을 바꾸면 후보가 출렁이고, 빼면 큰 종목이 빠진다. 미래 주식 수는 쓰지 않는다."""
        if mode == self.cand:
            return
        if mode not in ("tv20", "mcap"):
            raise ValueError(f"후보 순서 {mode}?")
        uni = self.p.f["universe"].fillna(False).astype(bool)
        tv = self.p.f["tv20_krw"].where(uni).to_numpy()
        key = tv
        if mode == "mcap":
            if "mcap" not in self.p.f:
                raise ValueError("패널에 mcap이 없음 — rl.data.panel로 다시 만들 것")
            mc = self.p.f["mcap"].where(uni).to_numpy()
            both = np.isfinite(mc) & np.isfinite(tv) & (tv > 0)
            n_uni = np.maximum(self.uni.sum(axis=1), 1)
            use = (np.isfinite(mc).sum(axis=1) / n_uni) >= self.MCAP_COVER
            import warnings
            with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)          # 시총 자료 없는 날 = 빈 중앙값 (거래대금 순으로 감)
                ratio = np.nanmedian(np.where(both, mc / tv, np.nan), axis=1)
            est = np.where(np.isfinite(mc), mc, tv * ratio[:, None])
            key = np.where(use[:, None], est, tv)
        self.order = [np.argsort(-np.nan_to_num(key[t], nan=-1.0))[: int(self.uni[t].sum())][: self.n_max]
                      for t in range(len(self.p.dates))]
        self.cand = mode

    @property
    def n_feat(self) -> int:
        return len(self.feats) + (N_AFFORD if self.afford else 0) + 1     # 순위 특성 + (살 수 있나) + 결측 플래그

    @staticmethod
    def afford_feats(env, codes: list[str]) -> np.ndarray:
        """r7 A (docs/verify/18): [N, 2] 0~1. ① 1주 가격/평가액 (로그, 0.5%→0 ~ 50%→1) ② ADV 상한/종목 상한.
        r6 정책은 순위만 봐서 1주 가격·거래대금 상한을 몰랐다 → 고른 종목의 23%가 실행되지 않았다."""
        t, e = env.state.t, env.equity()
        caps = env.cfg["shield"]["caps"]
        stock_cap, adv_frac = float(caps["stock"]), float(caps["adv_frac"])
        out = np.zeros((len(codes), N_AFFORD), np.float32)
        lo, hi = math.log(0.005), math.log(0.5)
        for j, c in enumerate(codes):
            px = env.p.at("close_raw", t, c)
            out[j, 0] = min(max((math.log(px / e) - lo) / (hi - lo), 0.0), 1.0) if px > 0 else 1.0
            tv = env.p.at("tv20_krw", t, c)
            out[j, 1] = min(max(adv_frac * tv / e / stock_cap, 0.0), 1.0) if tv == tv and tv > 0 else 0.0
        return out

    def post(self, env, w: dict) -> dict:
        """정책 비중 → 환경에 넘길 비중 (결정적 후처리, logprob 밖). 학습 롤아웃·AgentPolicy(검증·그림자·운용)가 같이 쓴다.
        순서: ① r8 적극 비중 예산(종목 합 ≤ active_max) ② 최소 주문 보정(min_lot)."""
        if self.reserve_max is not None:
            w = self.cap_reserve(w, self.reserve_max)
        if self.active_max is not None:
            w = self.tilt_budget(w, self.active_max)
        if self.min_lot:
            w = self.lift_min_lot(env, w, self.min_lot, self.active_max)
        return w

    @staticmethod
    def cap_reserve(w: dict, reserve_max: float) -> dict:
        """r9 (docs/verify/23): 단기채 + 현금 합이 reserve_max를 넘으면 같은 비율로 줄이고 줄인 몫은 KODEX 200으로.
        r8 정책은 종목을 기울이지 않고 KODEX를 팔아 단기채·현금으로 빠졌다(시장 시기 맞추기). 기울이기는 종목으로만 한다."""
        tot = sum(max(float(v), 0.0) for v in w.values()) or 1.0
        out = {k: max(float(v), 0.0) / tot for k, v in w.items()}
        rs = out.get(BOND, 0.0) + out.get(CASH, 0.0)
        if rs <= reserve_max + 1e-12:
            return out
        f = reserve_max / rs
        for k in (BOND, CASH):
            if k in out:
                out[k] *= f
        out[ETF] = out.get(ETF, 0.0) + rs * (1 - f)
        return out

    @staticmethod
    def tilt_budget(w: dict, active_max: float) -> dict:
        """r8: 종목 비중 합이 active_max를 넘으면 종목을 같은 비율로 줄이고 줄인 몫은 KODEX 200(코어)으로.
        '아무것도 안 함' = KODEX 200 그대로이고, 지수에서 벗어나는 몫(종목)에 예산을 둔다(추적오차 예산의 단순형)."""
        tot = sum(max(float(v), 0.0) for v in w.values()) or 1.0
        out = {k: max(float(v), 0.0) / tot for k, v in w.items()}
        st = sum(v for k, v in out.items() if k not in SPECIAL)
        if st <= active_max + 1e-12:
            return out
        f = active_max / st
        for k in list(out):
            if k not in SPECIAL:
                out[k] *= f
        out[ETF] = out.get(ETF, 0.0) + st * (1 - f)
        return out

    @staticmethod
    def lift_min_lot(env, w: dict, mode: int = 1, active_max: float | None = None) -> dict:
        """r7 B (docs/verify/18): 새로 고른 종목의 비중이 1주·최소 주문에 못 미치면 그만큼 KODEX 200 몫에서 가져와 올린다.
        종목 상한을 넘거나 ETF 몫이 모자라면 그대로 둔다(방패가 ETF로 돌림). 결정적 후처리 = 환경의 일부로 본다
        (롤아웃 logprob는 샘플한 비중 그대로). 학습·검증·그림자·운용이 모두 이 함수를 지난다."""
        t, e = env.state.t, env.equity()
        cap = float(env.cfg["shield"]["caps"]["stock"])
        out = dict(w)
        tot = sum(max(float(v), 0.0) for v in out.values()) or 1.0
        out = {k: max(float(v), 0.0) / tot for k, v in out.items()}
        for k in [k for k in out if k not in SPECIAL and k not in env.state.hold]:
            px = env.p.at("close_raw", t, k)
            if not (px > 0) or not env._traded(k, t):
                continue
            q = max(1, math.ceil(env.min_order / px))
            need = q * px * 1.003 / e                            # 반올림·하루 가격 차이 여유 0.3%
            if out[k] * e >= q * px or need > cap:
                continue
            add = need - out[k]
            if mode == 3:
                # r8 반올림: 필요한 몫의 절반 이상이면 KODEX 200에서 가져와 올리고, 아니면 KODEX 200으로 돌린다.
                # 코어(ETF 90%)에서 시작한 정책의 작은 종목 비중(약 1%)이 전부 1주로 커지면 '아무것도 안 함'이 사라진다
                st = sum(v for c, v in out.items() if c not in SPECIAL)
                fits = active_max is None or st + add <= active_max + 1e-9
                if out[k] >= 0.5 * need and out.get(ETF, 0.0) >= add and fits:
                    out[ETF] -= add
                    out[k] = need
                else:
                    out[ETF] = out.get(ETF, 0.0) + out.pop(k)
                continue
            if mode >= 2:                                        # 11-24: 채권·현금 위주 정책은 ETF 몫이 없어 못 올렸다(r7_s3 23~28%)
                srcs = [(ETF, 0.0), (BOND, 0.0), (CASH, 0.01)]     # ETF → 단기채 → 현금(1%는 남김) 순
                room = sum(max(out.get(a, 0.0) - keep, 0.0) for a, keep in srcs)
                if room >= add:
                    rest = add
                    for a, keep in srcs:
                        take = min(max(out.get(a, 0.0) - keep, 0.0), rest)
                        if take > 0:
                            out[a] -= take
                            rest -= take
                    out[k] = need
            elif out.get(ETF, 0.0) >= add:
                out[ETF] -= add
                out[k] = need
        return out

    @staticmethod
    def infeasible(env, codes: list[str]) -> np.ndarray:
        """r6 행동 마스킹 (docs/verify/16·17, Huang & Ontañón): 미보유 종목 중 이번 결정에 어떤 비중으로도 살 수 없는 것.
        ① 1주 가격 > 종목 상한 × 평가액(상한 안에서는 1주도 못 삼) ② 사다리 신규 매수 금지 단계 ③ 손절 쿨다운 ④ 그날 거래 없음.
        보유 종목은 언제나 고를 수 있다(유지·축소). 비중에 따라 갈리는 '최소 주문 미달'은 마스킹하지 않는다(벌점 없이 ETF로)."""
        from rl.shield.ladder import no_new_buys
        s, t = env.state, env.state.t
        e = env.equity()
        cap = float(env.cfg["shield"]["caps"]["stock"]) * e
        ban = no_new_buys(s.ladder.stage, env.cfg)
        out = np.zeros(len(codes), bool)
        for j, c in enumerate(codes):
            if c in s.hold:
                continue
            px = env.p.at("close_raw", t, c)
            out[j] = (ban or s.cooldown.get(c, -1) > t + 1 or not env._traded(c, t)
                      or not (px > 0) or px > cap)
        return out

    def build(self, env) -> Obs:
        s, t = env.state, env.state.t
        col = self.p.col
        held = [c for c in s.hold if c not in env.key_of]
        idx = list(self.order[t])
        vis = getattr(env, "visible", None)                     # 학습 증강: 에피소드마다 후보의 일부만 (7.5절)
        if vis is not None:
            idx = [i for i in idx if i in vis]
        for c in held:                                           # 보유 종목은 후보에서 빠져도 포함(매도만)
            i = col[c]
            if i not in idx:
                idx.append(i)
        idx = idx[: self.n_max + len(held)]
        codes = [self.p.codes[i] for i in idx]
        r = self.R[t, idx, :] if idx else np.zeros((0, len(self.feats)), np.float32)
        miss = np.isnan(r).any(axis=1, keepdims=True).astype(np.float32)
        parts = [np.nan_to_num(r, nan=0.5)] + ([self.afford_feats(env, codes)] if self.afford else []) + [miss]
        X = np.concatenate(parts, axis=1).astype(np.float32)
        e = env.equity()
        H = np.zeros((len(codes), N_H), np.float32)
        for j, c in enumerate(codes):
            h = s.hold.get(c)
            if h:
                px = env._px(c, t)
                H[j] = [h.units * px / e, min(h.days / 60, 2.0), px / h.cost - 1, px / h.peak - 1, 0.0]
            if s.cooldown.get(c, -1) > t + 1:
                H[j, 4] = 1.0
        stage = s.ladder.stage
        eh = s.equity_hist[-21:]
        vol20 = float(np.std(np.diff(np.log(eh)))) * math.sqrt(252) if len(eh) > 2 else 0.0
        G = np.zeros(N_G, np.float32)
        G[0] = s.cash / e
        G[1] = e / s.hwm - 1
        onehot = np.zeros(5, np.float32)
        onehot[min(stage, 4)] = 1.0
        G[2:7] = onehot
        G[7] = exposure_cap(stage, env.cfg)
        G[8] = vol20
        G[9] = (math.log(env.seed) - math.log(3e6)) / math.log(5)
        return Obs(codes, X, H, G, self.M[t], self.infeasible(env, codes) if self.mask else None)
