"""상위 Agent 일봉 환경 — 설계서 7장(MDP), 7.1(체결 모델), 7.4(보상), 10장(방패), P7·P11.

정책은 t일 장 마감 후 t일까지의 정보로 목표 비중을 내고, 환경이 t+1일에 집행한다.

    env = PortfolioEnv(Panel.load(data/panel), cfg, seed_krw=5_000_000)
    env.reset("2012-01-02")
    while not env.done:
        w = policy(env.view, env.state)          # {코드: 비중, ETF/BOND/CASH 포함}
        info = env.step(w)

체결 (7.1절, 일봉 근사)
- 매도: 시가 × (1 − 슬리피지) − 수수료 − 거래세
- 매수: (시가+고가+저가+종가)/4 × (1 + 슬리피지) + 수수료. **정수 주**, 실제 시드 금액, 최소 주문 금액 미만은 생략
- 손절(V14): 시가 ≤ 손절선 → 시가, 저가 ≤ 손절선 → 손절선. 같은 날 산 종목도 매수 뒤 저가가 왔다고 본다
- 상장폐지: 마지막 거래 다음 날 직전가 × (1 − 정지 헤어컷 30%)로 현금화 (V20, 보수적)

방패: 상한 사영(project_caps), 쿨다운, 낙폭 사다리(노출 상한·신규 매수 금지), 무거래 밴드, 절대·트레일링 손절.
보상: log(1+R^p−C) − log(1+R^b) − λ·max(0,−R^p) − κ·‖w_raw − w_exec‖₁
      R^b = upper.reward.benchmark: kodex200(분배금 포함 ETF 가격, 2026-11-10~) / kospi200(가격지수, 옛 run)
      평가 지표(metrics)·위험 조건은 그대로 KOSPI200 가격지수 기준

한계(문서화): 배당 미포함(종목·ETF·벤치마크 모두 가격 기준 — 비교는 공정하지만 절대 수익은 낮게 나옴),
업종·중형주 상한은 과거 시점 분류가 없어 빼고 종목·ADV·종목 수 상한만 적용, 월말 정산·입금 없음.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from rl.common import BOND, CASH, ETF, SPECIAL, stock_keys
from rl.env.costs import sell_tax_rate, slippage_rate, tick_size
from rl.shield.caps import AssetMeta, cap_etf_share, project_caps
from rl.shield.ladder import LadderState, apply_exposure_cap, no_new_buys, update_stage

def _l1(a: dict, b: dict) -> float:
    return float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)))


OPTIONAL = ("mcap",)          # r10 후보 순서(시가총액) — 2026-12-01
NEED = ("px", "ret", "close_raw", "open_rel", "high_rel", "low_rel", "tv20_krw", "vol_20", "universe")


SECTOR_OVERRIDES = Path(__file__).resolve().parents[1] / "configs" / "sector_overrides.yaml"


def load_sector_overrides(path: Path = SECTOR_OVERRIDES) -> dict[str, str]:
    """업종 보정 (지주사 '금융'·조선 '운송장비' 분류 문제, configs/sector_overrides.yaml)."""
    try:
        import yaml
        raw = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    except Exception:
        return {}
    return {str(c).zfill(6): str(s) for c, s in raw.items() if s}


def load_sectors(listing: Path, overrides: dict[str, str] | None = None) -> dict[str, str]:
    """키움 종목 목록의 업종(현재 값) + 보정. 과거 업종 이력은 없어 현재 값으로 근사한다 — 업종 상한에만 쓰고 특성에는 안 쓴다."""
    try:
        df = pd.read_parquet(listing, columns=["Code", "Sector"])
        out = {str(c).zfill(6): str(s) for c, s in zip(df["Code"], df["Sector"]) if isinstance(s, str) and s.strip()}
    except Exception:
        out = {}
    ov = load_sector_overrides() if overrides is None else overrides
    out.update({str(c).zfill(6): str(v) for c, v in ov.items()})
    return out


# ── 패널 접근 (시점 규칙: t일까지만 보이게) ────────────────
class Panel:
    def __init__(self, frames: dict[str, pd.DataFrame], market: pd.DataFrame,
                 sector: dict[str, str] | None = None):
        self.f = frames
        self.market = market
        # 종목 → 업종 (업종 상한용). 없는 종목은 meta()에서 종목마다 다른 값으로 둔다(한 업종으로 뭉치지 않게)
        self.sector = sector or {}
        self.dates = frames["px"].index
        self.codes = list(frames["px"].columns)
        self.col = {c: i for i, c in enumerate(self.codes)}
        self.a = {k: v.to_numpy() for k, v in frames.items()}           # 빠른 접근용

    @classmethod
    def load(cls, panel_dir: Path, extra: tuple[str, ...] = (), total_return: bool = False) -> "Panel":
        """total_return=True: 종목 수익에 현금배당을 넣은 가격(px_tr)으로 평가·보상 (재검증 4단계).
        ETF는 원래 분배금 포함. 특성 계산은 패널을 만들 때 이미 끝나 있어 영향 없음."""
        names = list(dict.fromkeys(NEED + tuple(extra)))
        frames = {n: pd.read_parquet(Path(panel_dir) / f"{n}.parquet") for n in names}
        for n in OPTIONAL:                                       # 있으면 싣는다 (옛 패널엔 없음)
            if n not in frames and (Path(panel_dir) / f"{n}.parquet").exists():
                frames[n] = pd.read_parquet(Path(panel_dir) / f"{n}.parquet")
        if total_return and (Path(panel_dir) / "px_tr.parquet").exists():
            frames["px"] = pd.read_parquet(Path(panel_dir) / "px_tr.parquet")
        px = frames["px"]
        frames = {k: v.reindex(index=px.index, columns=px.columns) for k, v in frames.items()}
        return cls(frames, pd.read_parquet(Path(panel_dir) / "_market.parquet").reindex(px.index),
                   sector=load_sectors(Path(panel_dir).parent / "meta" / "listing.parquet"))

    def at(self, name: str, t: int, code: str) -> float:
        return float(self.a[name][t, self.col[code]])


class View:
    """정책에 주는 읽기 창. t일 이후 행은 보이지 않는다(E0-④)."""

    def __init__(self, panel: Panel):
        self._p, self.t = panel, 0

    @property
    def date(self) -> pd.Timestamp:
        return self._p.dates[self.t]

    def row(self, name: str) -> pd.Series:
        return self._p.f[name].iloc[self.t]

    def hist(self, name: str, n: int) -> pd.DataFrame:
        return self._p.f[name].iloc[max(0, self.t - n + 1): self.t + 1]

    def market(self, n: int = 1) -> pd.DataFrame:
        return self._p.market.iloc[max(0, self.t - n + 1): self.t + 1]

    def universe(self) -> list[str]:
        u = self._p.a["universe"][self.t]
        return [self._p.codes[i] for i in np.flatnonzero(u == True)]   # noqa: E712 (NaN 안전)


# ── 상태 ────────────────────────────────────────────────
@dataclass
class Holding:
    units: float            # 정제 가격 지수 단위 수량 (액면분할 등은 지수에 이미 반영)
    cost: float             # 평균 매입 지수가 (손절 기준)
    peak: float             # 보유 중 최고 지수가 (트레일링)
    days: int = 0
    k_entry: float = float("nan")   # 매수 시점 KOSPI200 (시간 손절의 지수 대비 성과)
    tstop_done: bool = False        # 시간 손절(절반 매도)은 종목당 한 번만


@dataclass
class EnvState:
    t: int
    cash: float
    hold: dict[str, Holding] = field(default_factory=dict)
    hwm: float = 0.0
    ladder: LadderState = field(default_factory=LadderState)
    cooldown: dict[str, int] = field(default_factory=dict)          # 코드 → 매수 가능해지는 t
    equity_hist: list[float] = field(default_factory=list)
    bench_hist: list[float] = field(default_factory=list)
    expo_hist: list[float] = field(default_factory=list)       # 주식(개별+KOSPI200 ETF) 노출 비율
    shadow_hist: list[float] = field(default_factory=list)     # 방패 없이 정책 비중을 그대로 들었을 때 (10.6절)
    carry: dict[str, float] | None = None                      # 하루 매수 한도로 다 못 산 목표 (다음 날 이어서 산다)
    dec_cash: float | None = None                              # 마지막 결정의 목표 현금 비중 (cash_sweep=stops)


@dataclass
class StepInfo:
    date: pd.Timestamp
    equity: float
    ret: float
    bench_ret: float
    cost: float
    reward: float
    turnover: float
    shield_l1: float
    stops: list[str]
    weights: dict[str, float]


class PortfolioEnv:
    def __init__(self, panel: Panel, cfg: dict, seed_krw: float = 5_000_000,
                 lambda_down: float | None = None, kappa: float | None = None,
                 etf_max: float | None = None, reward_bench: str | None = None, turnover_pen: float = 0.0,
                 down_rel: bool = False, kappa_mode: str = "all"):
        self.p, self.cfg, self.seed = panel, cfg, float(seed_krw)
        # RL 정책 출력의 ETF 상한(upper.action.etf_max). 비교용 규칙 정책(ETF 100% 등)은 None으로 둔다
        self.etf_max = etf_max
        rw = cfg["upper"]["reward"]
        self.lam = float(rw["lambda_down"] if lambda_down is None else lambda_down)
        self.kappa = float(rw["kappa_shield"] if kappa is None else kappa)
        self.tpen = float(turnover_pen or 0.0)                    # 회전율 벌점 (재검증 5단계 실험)
        # 하락 벌점 기준 (2026-11-19 e7, 근거 docs/verify/14_ppo_lecture_review_2026-11-19.md):
        #  False(예전) = max(0, −R^p): 주식을 들고 있는 것만으로 벌점 — 변동성 17%면 주식 100%일 때 λ 0.1에서 연 약 11%,
        #  0.3에서 약 32% (E[max(0,−r)] = σ_일/√(2π)). 한국 주식 기대수익 연 5~8%보다 커서 'KODEX 200 넘기' 목표와 반대 방향.
        #  True = max(0, −(log(1+R^p) − log(1+R^b))): KODEX 200보다 못한 날만 벌함 → 시장 노출 자체는 벌하지 않는다
        self.down_rel = bool(down_rel)
        # r6 (docs/verify/16·17): "safety" = κ를 종목·업종·ETF 상한 초과(정책이 피할 수 있는 것)에만. "all" = 예전(집행 제약·사다리·밴드 포함)
        if kappa_mode not in ("all", "safety"):
            raise ValueError(f"kappa_mode {kappa_mode!r}")
        self.kappa_mode = kappa_mode
        self._l1_safe = 0.0
        a = cfg["assets"]
        self.code_of = {ETF: a["kospi200_etf"], BOND: a["bond_etf"]}
        self.key_of = {v: k for k, v in self.code_of.items()}
        self.view = View(panel)
        self.state: EnvState | None = None
        self.end_t = len(panel.dates) - 1
        self.min_order = float(cfg["orders"]["min_order_value_krw"]) / 2   # 실운용 마지막 회차 기준
        self.band = float(cfg["upper"]["no_trade_band"])
        # 주 단위 처리 (2026-11-13 비교용, 기본 = 예전 그대로): 정수 주 내림 때문에 작은 시드에서 현금이 남는다
        #  lot_rounding: floor = 내림 / nearest = 반 주 이상 모자라면 1주 더(종목·ETF 상한 안에서)
        #  cash_sweep: 남는 현금을 KODEX 200 정수 주로. 이 몫은 ETF 상한에서 빼 준다. 사다리 2단계 이상이면 안 함
        #    false/off · true/decision = 그날 목표 현금 + cash_min 초과분(1주 내림 잔여만)
        #    stops = 마지막 결정의 목표 현금 + cash_min 초과분(손절·시간 손절 대금도 다음 결정까지 ETF로)
        #    all = cash_min 초과 전부(모델이 고른 현금도 ETF로)
        sh = cfg["shield"]
        self.lot_mode = str(sh.get("lot_rounding", "floor"))
        sw = sh.get("cash_sweep", False)
        self.sweep_mode = "decision" if sw is True else ("off" if not sw else str(sw))
        self.sweep = self.sweep_mode != "off"
        # 부분 이동(Gârleanu–Pedersen 2013): 결정일에 목표 쪽으로 이 비율만큼만 움직인다. 1 = 끔(한 번에 목표로)
        self.tau = float(cfg["upper"].get("partial_rebalance", 1.0) or 1.0)
        k200 = panel.market["kospi200"].ffill()
        self.bench = k200.to_numpy()
        # 보상 기준: KOSPI200 가격지수는 배당이 빠져 ETF만 들어도 보상이 +로 나온다 → KODEX 200 수정가격(분배금 포함)
        rb = (reward_bench or rw.get("benchmark", "kospi200")).lower()
        etf_code = self.code_of[ETF]
        if rb in ("kodex200", "etf") and etf_code in panel.col:
            self.rbench = pd.Series(panel.a["px"][:, panel.col[etf_code]], index=panel.dates).ffill().to_numpy()
        else:
            self.rbench = self.bench
        # 평가 기준(1단계 결정 2026-11-10): 'KODEX 200 총수익 그냥 보유'. 성과 지표·위험 조건(metrics)이 이것과 비교한다.
        # 사다리·시간 손절의 '시장 대비'는 그대로 KOSPI200 지수(self.bench)
        eb = str(cfg["upper"].get("eval_benchmark", "kospi200")).lower()
        if eb in ("kodex200", "kodex200_tr") and etf_code in panel.col:
            self.ebench = pd.Series(panel.a["px"][:, panel.col[etf_code]], index=panel.dates).ffill().to_numpy()
        else:
            self.ebench = self.bench
        self.last_alive = {c: int(np.flatnonzero(~np.isnan(panel.a["px"][:, i]))[-1])
                           if np.isfinite(panel.a["px"][:, i]).any() else -1
                           for c, i in panel.col.items()}

    # ── 기본 ────────────────────────────────────────────
    def reset(self, start, end=None) -> EnvState:
        t0 = int(self.p.dates.searchsorted(pd.Timestamp(start)))
        self.end_t = int(self.p.dates.searchsorted(pd.Timestamp(end), side="right")) - 1 if end else len(self.p.dates) - 1
        self.state = EnvState(t=t0, cash=self.seed, hwm=self.seed)
        self.state.equity_hist.append(self.seed)
        self.state.bench_hist.append(self.bench[t0])
        self.state.shadow_hist.append(1.0)
        self.view.t = t0
        return self.state

    @property
    def done(self) -> bool:
        return self.state.t >= self.end_t

    def _px(self, code: str, t: int) -> float:
        """t일 정제 가격 지수. 거래 없던 날은 직전 값."""
        col = self.p.a["px"][:, self.p.col[code]]
        x = col[t]
        if np.isnan(x):
            prev = col[:t + 1]
            ok = prev[~np.isnan(prev)]
            return float(ok[-1]) if len(ok) else math.nan
        return float(x)

    def equity(self, t: int | None = None) -> float:
        s = self.state
        t = s.t if t is None else t
        return s.cash + sum(h.units * self._px(c, t) for c, h in s.hold.items())

    def weights_now(self) -> dict[str, float]:
        e = self.equity()
        w = {self.key_of.get(c, c): h.units * self._px(c, self.state.t) / e for c, h in self.state.hold.items()}
        w[CASH] = self.state.cash / e
        return w

    def _atr20(self, code: str, t: int) -> float:
        """20일 평균 true range / 종가 (trader._atr과 같은 정의, 비율로)."""
        i = self.p.col[code]
        lo_, hi_ = max(1, t - 19), t + 1
        px = self.p.a["px"][lo_ - 1:hi_, i]
        prev = px[:-1] / px[1:]                                      # 전날 종가 / 오늘 종가
        h, l = self.p.a["high_rel"][lo_:hi_, i], self.p.a["low_rel"][lo_:hi_, i]
        tr = np.fmax(h, prev) - np.fmin(l, prev)
        return float(np.nanmean(tr)) if np.isfinite(tr).any() else float("nan")

    def _lots(self, x: float) -> int:
        """x주어치 → 살 주 수 (lot_rounding)."""
        return int(x + 0.5) if self.lot_mode == "nearest" else int(x)

    def _cap_of(self, c: str) -> float:
        k = self.key_of.get(c)
        if k == ETF:
            return self.etf_max if self.etf_max is not None else 1.0
        if k == BOND:
            return 1.0
        return float(self.cfg["shield"]["caps"]["stock"])

    def _buy(self, c: str, q: int, raw_px: float, slip: float, ratio: float, t1: int) -> float:
        """q주 사기 → 체결 금액(수수료 제외). 현금·보유 갱신."""
        s = self.state
        val = q * raw_px
        fee = val * (slip + self.cfg["costs"]["fee_rate"])
        s.cash -= val + fee
        r1 = self._px(c, t1)
        units = val / (r1 * ratio)                     # 지수 단위로 환산 (지수 체결가 = r1 × ratio)
        h = s.hold.get(c)
        if h:
            h.cost = (h.cost * h.units + r1 * ratio * units) / (h.units + units)
            h.units += units
        else:
            s.hold[c] = Holding(units, r1 * ratio, r1 * ratio, 0, float(self.bench[t1]))
        return fee

    def _traded(self, code: str, t: int) -> bool:
        return not np.isnan(self.p.a["px"][t, self.p.col[code]])

    def _slip(self, code: str, t: int, value: float) -> float:
        px_raw = self.p.at("close_raw", t, code)
        tv = self.p.at("tv20_krw", t, code)
        sig = self.p.at("vol_20", t, code)
        is_etf = code in self.key_of
        tick = tick_size(px_raw, "KOSPI", self.p.dates[t].date(), self.cfg["costs"], is_etf)
        return slippage_rate(value, tv if tv > 0 else 0.0, sig if np.isfinite(sig) else 0.03,
                             px_raw, tick, self.cfg["costs"]["slippage"]["daily"])

    # ── 방패: 정책 비중 → 집행 비중 ─────────────────────
    def hold_target(self) -> dict[str, float]:
        """결정 사이 날에 넘길 비중: 하루 매수 한도로 못 산 목표가 있으면 그것, 아니면 현재 비중(유지)."""
        return dict(self.state.carry) if self.state.carry else self.weights_now()

    def shield(self, w_raw: dict[str, float], hold: bool = False) -> dict[str, float]:
        """hold=True: 결정 사이 날(입력 = hold_target()). 정책 출력이 아니라 이미 집행된 비중이므로 ETF 상한을 다시 걸지 않는다.
        결정일에 '못 사는 종목 몫'으로 30%를 넘긴 ETF(집행 제약 예외)를 다음 날 깎아 종목·단기채로 옮기면
        정책이 고르지 않은 매매·비용·κ 벌점이 RL에만 붙는다(2026-11-18 코드 검토 B1). 실운용 trader도 유지일엔
        결정일 목표를 그대로 쓰고 ETF 상한을 다시 걸지 않는다. 종목·업종 상한·사다리·밴드는 그대로 적용."""
        s, t = self.state, self.state.t
        e = self.equity()
        etf_max = None if hold else self.etf_max
        w = {k: max(float(v), 0.0) for k, v in w_raw.items()}
        tot = sum(w.values())
        w = {k: v / tot for k, v in w.items()} if tot > 0 else {CASH: 1.0}
        sweep_over = (max(self.weights_now().get(ETF, 0.0) - etf_max, 0.0)
                      if self.sweep and etf_max is not None else 0.0)
        w_in = dict(w)
        w, _ = cap_etf_share(w, None if etf_max is None else etf_max + sweep_over,
                             float(self.cfg["shield"]["caps"]["stock"]))
        l1_safe = _l1(w_in, w)                                # ETF 상한 초과(정책 출력 자체의 상한 위반)
        held = {self.key_of.get(c, c) for c in s.hold}
        uni = set(self.view.universe())
        ban_new = no_new_buys(s.ladder.stage, self.cfg)
        exempt = 0.0                                          # 못 사는 종목 몫(집행 제약) — ETF 상한에서 뺀다
        for k in stock_keys(w):
            ok = (k in uni and self._traded(k, t) and s.cooldown.get(k, -1) <= t + 1
                  and not (ban_new and k not in held))
            if ok and k not in held:
                # 실운용 trader의 too_small 규칙과 같게(P7): 1주 가격 때문에 최소 주문도 못 채우면 ETF로
                px_raw = self.p.at("close_raw", t, k)
                ok = px_raw > 0 and self._lots(w[k] * e / px_raw) * px_raw >= self.min_order
            if not ok and k not in held:
                amt = w.pop(k)
                w[ETF] = w.get(ETF, 0.0) + amt               # 살 수 없는 종목 몫은 ETF로
                exempt += amt
        w_feas = dict(w)                                      # 집행 제약(못 사는 종목 → ETF) 뒤 = 정책이 피할 수 없는 부분 제외
        meta = {k: AssetMeta(sector=self.p.sector.get(k) or f"_{k}",
                             adv_cap=self.cfg["shield"]["caps"]["adv_frac"] *
                             max(self.p.at("tv20_krw", t, k), 0.0) / e) for k in stock_keys(w)}
        w = project_caps(w, meta, self.cfg["shield"]["caps"]).weights
        if etf_max is not None:
            # 상한 사영이 ETF로 옮긴 몫(종목·업종 상한 초과)도 ETF 상한을 넘지 않게 → 단기채로
            w, _ = cap_etf_share(w, etf_max + exempt + sweep_over, float(self.cfg["shield"]["caps"]["stock"]),
                                 to_stocks=False)
        l1_safe += _l1(w_feas, w)                             # 종목·업종·ADV 상한과 그 뒤 ETF 상한
        self._l1_safe = l1_safe
        w, _ = apply_exposure_cap(w, s.ladder.stage, self.cfg)
        now = self.weights_now()
        if self.tau < 1.0:
            # 현재와 목표의 볼록 결합이라 종목·업종·ETF 상한은 그대로 지켜진다(둘 다 지키면). 사다리 노출 상한은
            # 현재 비중이 넘을 수 있어(단계가 막 올라간 날) 다시 건다. 결정 사이 날은 목표 = 현재라 영향 없음
            keys = (set(w) | set(now)) - {CASH}
            tgt = w
            w = {k: now.get(k, 0.0) + self.tau * (w.get(k, 0.0) - now.get(k, 0.0)) for k in keys}
            # 목표에서 빠진 종목: 이번에 줄일 몫(τ × 현재)이 무거래 밴드보다 작으면 전부 정리한다.
            # 안 그러면 밴드가 작은 잔여를 '거래 안 함'으로 묶어 영원히 남고, 결국 손절로 하나씩 나간다
            # (2026-11-11 데스크톱 비교: 부분 이동에서 손절 연 50~70회 폭증의 원인)
            for k in keys:
                if tgt.get(k, 0.0) <= 1e-9 and self.tau * now.get(k, 0.0) < self.band:
                    w[k] = 0.0
            w = {k: v for k, v in w.items() if v > 1e-6}
            w, _ = apply_exposure_cap(w, s.ladder.stage, self.cfg)
        # 무거래 밴드: 목표와 현재 차이가 작으면 현재 비중 유지
        for k in set(w) | set(now):
            if k == CASH:
                continue
            if abs(w.get(k, 0.0) - now.get(k, 0.0)) < self.band and k in now and w.get(k, 0) > 0:
                w[k] = now[k]
        w[CASH] = max(1.0 - sum(v for k, v in w.items() if k != CASH), 0.0)
        if self.sweep_mode in ("stops", "all") and s.ladder.stage < 2:
            # 쓸어 담은 KODEX 200을 결정일에 팔았다가 다시 사지 않게: 남길 현금을 넘는 몫만큼 ETF를 그대로 둔다
            keep = 0.0 if self.sweep_mode == "all" else (s.dec_cash or 0.0)
            room = w[CASH] - keep - float(self.cfg["shield"]["caps"]["cash_min"])
            mv = min(max(room, 0.0), max(now.get(ETF, 0.0) - w.get(ETF, 0.0), 0.0))
            if mv > 0:
                w[ETF] = w.get(ETF, 0.0) + mv
                w[CASH] -= mv
        return w

    # ── 하루 진행 ────────────────────────────────────────
    def step(self, w_raw: dict[str, float], hold: bool = False) -> StepInfo:
        """hold=True: 결정 사이 날(w_raw = hold_target()). shield 설명 참고."""
        s = self.state
        t, t1 = s.t, s.t + 1
        cfg_c = self.cfg["costs"]
        e0 = self.equity(t)
        w_exec = self.shield(w_raw, hold=hold)
        l1 = sum(abs(w_raw.get(k, 0.0) - w_exec.get(k, 0.0)) for k in set(w_raw) | set(w_exec))
        l1_pen = self._l1_safe if self.kappa_mode == "safety" else l1      # 보상에 쓰는 몫 (shield_l1 기록은 전체 그대로)
        cost = traded = 0.0
        stops: list[str] = []
        day = self.p.dates[t1]

        # 0) 상장폐지(더 이상 거래가 없음): 직전가 × (1 − 헤어컷)
        for c in list(s.hold):
            if self.last_alive.get(c, -1) < t1 and self.last_alive.get(c, -1) < len(self.p.dates) - 1:
                h = s.hold.pop(c)
                s.cash += h.units * self._px(c, t) * (1 - self.cfg["shield"]["halted_haircut"])

        # 패널에 없는 자산(예: 단기채 ETF 데이터 없음)은 현금으로 둔다
        target_val = {c: v * e0 for k, v in w_exec.items() if k != CASH
                      for c in [self.code_of.get(k, k)] if c in self.p.col}

        # 1) 매도 (시가)
        for c, h in list(s.hold.items()):
            if not self._traded(c, t1):
                continue
            px_o = self._px(c, t1) * self.p.at("open_rel", t1, c)
            cur = h.units * self._px(c, t)
            want = target_val.get(c, 0.0)
            if cur - want <= 0 or (want > 0 and cur - want < self.min_order):
                continue
            sell_units = h.units if want <= 0 else (cur - want) / self._px(c, t)
            sell_units = min(sell_units, h.units)
            val = sell_units * px_o
            slip = self._slip(c, t1, val)
            is_etf = c in self.key_of
            fee = val * cfg_c["fee_rate"] + val * sell_tax_rate("KOSPI", day.date(), cfg_c, is_etf) + val * slip
            s.cash += val - fee
            cost += fee
            traded += val
            h.units -= sell_units
            if h.units <= 1e-12:
                s.hold.pop(c)
                if not is_etf:
                    s.cooldown[c] = t1 + 1 + int(self.cfg["shield"]["cooldown"]["rebalance"])

        # 2) 매수 (OHLC4 근사, 정수 주)
        # 하루 매수 한도(shield.env_daily_buy_cap, 기본 끔): 실운용 trader의 '하루 정책 매수 ≤ 평가액 60%'와 같게.
        # 못 산 몫은 목표를 carry로 남겨 다음 날 이어서 산다(trader도 목표를 매일 유지하며 산다). 손절·방패 매수는 없음
        cap_on = bool(self.cfg["shield"].get("env_daily_buy_cap", False))
        budget = float(self.cfg["shield"]["limits"]["max_daily_turnover"]) * e0 if cap_on else float("inf")
        short = False
        buys = sorted(((c, v) for c, v in target_val.items()), key=lambda kv: -kv[1])
        for c, want in buys:
            if not self._traded(c, t1):
                continue
            h = s.hold.get(c)
            cur = h.units * self._px(c, t) if h else 0.0
            add = want - cur
            if add >= self.min_order and add > budget:
                add, short = budget, True
            if add < self.min_order:
                continue
            r1 = self._px(c, t1)
            ratio = (self.p.at("open_rel", t1, c) + self.p.at("high_rel", t1, c)
                     + self.p.at("low_rel", t1, c) + 1.0) / 4
            raw_px = self.p.at("close_raw", t1, c) * ratio
            slip = self._slip(c, t1, add)
            unit_cost = raw_px * (1 + slip) * (1 + cfg_c["fee_rate"])
            q = int(min(add, s.cash * 0.999) // unit_cost)
            if (self.lot_mode == "nearest" and add / unit_cost - q >= 0.5 and add / unit_cost < q + 1
                    and (q + 1) * unit_cost <= s.cash * 0.999
                    and cur + (q + 1) * raw_px <= self._cap_of(c) * e0 + 1e-6):
                q += 1                                         # 반 주 이상 모자라면 1주 더 (상한·현금 안에서)
            if q <= 0 or q * raw_px < self.min_order:
                continue
            budget -= q * raw_px
            cost += self._buy(c, q, raw_px, slip, ratio, t1)
            traded += q * raw_px
        if self.sweep and s.ladder.stage < 2:
            c = self.code_of[ETF]
            keep = {"all": 0.0, "stops": s.dec_cash if s.dec_cash is not None else w_exec.get(CASH, 0.0)}.get(
                self.sweep_mode, w_exec.get(CASH, 0.0))
            spare = s.cash - (keep + float(self.cfg["shield"]["caps"]["cash_min"])) * e0
            if self._traded(c, t1) and spare > 0:
                ratio = (self.p.at("open_rel", t1, c) + self.p.at("high_rel", t1, c)
                         + self.p.at("low_rel", t1, c) + 1.0) / 4
                raw_px = self.p.at("close_raw", t1, c) * ratio
                slip = self._slip(c, t1, spare)
                q = int(spare // (raw_px * (1 + slip) * (1 + cfg_c["fee_rate"])))
                if q > 0 and q * raw_px >= self.min_order:
                    cost += self._buy(c, q, raw_px, slip, ratio, t1)
                    traded += q * raw_px

        s.carry = dict(w_exec) if short else None

        # 3) 손절 (일봉 근사) — 실운용 trader와 같은 기준(P7)
        #    절대 손절: 저가가 닿으면 발동(보수적, V14). 시가 ≤ 손절선이면 시가 체결(갭 하락).
        #    트레일링: 종가가 최고 종가 − k·ATR20(true range) 아래면 종가 체결
        #    (실운용은 5분 간격 두 번 연속 하회 — 장중 잠깐 닿는 것은 무시하므로 저가보다 종가가 가깝다)
        sh = self.cfg["shield"]
        for c, h in list(s.hold.items()):
            if c in self.key_of or not self._traded(c, t1):
                continue
            r1 = self._px(c, t1)
            o, lo = r1 * self.p.at("open_rel", t1, c), r1 * self.p.at("low_rel", t1, c)
            abs_stop = h.cost * (1 + sh["abs_stop"])
            fill = o if o <= abs_stop else (abs_stop if lo <= abs_stop else None)
            if fill is None:
                atr = self._atr20(c, t1) * r1
                gain_max = h.peak / h.cost - 1
                k = (sh["trailing_atr"]["gain30"] if gain_max >= .3 else
                     sh["trailing_atr"]["gain10"] if gain_max >= .1 else sh["trailing_atr"]["base"])
                if np.isfinite(atr) and atr > 0 and r1 < h.peak - k * atr:
                    fill = r1
            if fill is None:
                h.peak = max(h.peak, r1)
                h.days += 1
                # 시간 손절 (10.2절, 실운용 trader와 같은 규칙): 오래 들고 손실이면서 지수보다 크게 뒤처지면 절반(또는 전량)
                ts = sh["time_stop"]
                gain = r1 / h.cost - 1
                rel = gain - (self.bench[t1] / h.k_entry - 1) if np.isfinite(h.k_entry) and h.k_entry > 0 else 0.0
                if not h.tstop_done and h.days >= ts["days"] and gain < 0 and rel <= ts["rel_kospi"]:
                    frac = 0.5 if ts["action"] == "half" else 1.0
                    val = h.units * frac * r1
                    slip = self._slip(c, t1, val)
                    fee = val * (cfg_c["fee_rate"] + sell_tax_rate("KOSPI", day.date(), cfg_c) + slip)
                    s.cash += val - fee
                    cost += fee
                    traded += val
                    h.units *= 1 - frac
                    h.tstop_done = True
                    if h.units <= 1e-12:
                        s.hold.pop(c)
                    s.cooldown[c] = t1 + 1 + int(sh["cooldown"]["non_rebalance_sell"])
                    stops.append(c)
                continue
            val = h.units * fill
            slip = self._slip(c, t1, val)
            fee = val * (cfg_c["fee_rate"] + sell_tax_rate("KOSPI", day.date(), cfg_c) + slip)
            s.cash += val - fee
            cost += fee
            traded += val
            s.hold.pop(c)
            s.cooldown[c] = t1 + 1 + int(sh["cooldown"]["stop"])
            stops.append(c)

        # 4) 평가·보상
        s.t = t1
        self.view.t = t1
        e1 = self.equity(t1)
        rp = e1 / e0 - 1
        rb = self.bench[t1] / self.bench[t] - 1 if self.bench[t] > 0 else 0.0
        rr = self.rbench[t1] / self.rbench[t] - 1 if self.rbench[t] > 0 and np.isfinite(self.rbench[t1]) else rb
        re_ = self.ebench[t1] / self.ebench[t] - 1 if self.ebench[t] > 0 and np.isfinite(self.ebench[t1]) else rb
        reward = (math.log(max(1 + rp, 1e-9)) - math.log(max(1 + rr, 1e-9))
                  - self.lam * max(0.0, -(math.log(max(1 + rp, 1e-9)) - math.log(max(1 + rr, 1e-9))) if self.down_rel else -rp)
                  - self.kappa * l1_pen - self.tpen * (traded / e0 if e0 else 0.0))
        s.hwm = max(s.hwm, e1)
        s.equity_hist.append(e1)
        s.bench_hist.append(self.bench[t1])
        bond = self.code_of[BOND]
        s.expo_hist.append(sum(h.units * self._px(c, t1) for c, h in s.hold.items() if c != bond) / e1)
        # 그림자: 정책 원래 비중(w_raw)의 종가 대비 수익
        tot = sum(max(v, 0.0) for v in w_raw.values()) or 1.0
        sh_r = 0.0
        for k, v in w_raw.items():
            c = self.code_of.get(k, k)
            if k != CASH and c in self.p.col and v > 0:
                a, b = self._px(c, t), self._px(c, t1)
                if a > 0 and np.isfinite(a) and np.isfinite(b):
                    sh_r += v / tot * (b / a - 1)
        s.shadow_hist.append(s.shadow_hist[-1] * (1 + sh_r))
        eh, bh, sh_h = s.equity_hist, s.bench_hist, s.shadow_hist
        if len(eh) > 21:
            b20 = bh[-1] / bh[-21] - 1
            ex20 = (eh[-1] / eh[-21] - 1) - float(np.mean(s.expo_hist[-20:])) * b20   # V21 노출 보정
            shadow = (sh_h[-1] / sh_h[-21] - 1, b20)
        else:
            ex20, shadow = 0.0, None
        s.ladder = update_stage(s.ladder, e1 / s.hwm - 1, ex20, e1, self.seed, self.cfg, shadow=shadow)
        return StepInfo(day, e1, rp, re_, cost, reward, traded / e0 if e0 else 0.0, l1, stops, w_exec)


# ── 평가 ────────────────────────────────────────────────
def run(env: PortfolioEnv, policy, start, end=None, rebalance: "str | int" = "monthly") -> pd.DataFrame:
    """policy(view, env) → 비중 dict. rebalance='monthly'면 매월 첫 거래일 장 마감 후에만 새로 묻고
    ('daily' = 매일, 정수 k = k거래일마다),
    그 사이에는 '현재 비중 유지'(방패·손절만 작동)."""
    env.reset(start, end)
    rows, last_month, w, i = [], None, {CASH: 1.0}, 0
    every = rebalance if isinstance(rebalance, int) else (1 if rebalance == "daily" else None)
    while not env.done:
        d = env.view.date
        due = (i % every == 0) if every else (d.year, d.month) != last_month
        i += 1
        if due:
            w = policy(env.view, env)
            env.state.dec_cash = float(w.get(CASH, 0.0)) / (sum(max(float(v), 0.0) for v in w.values()) or 1.0)
            last_month = (d.year, d.month)
            w_hold = None
        else:
            w_hold = env.hold_target()
        info = env.step(w if w_hold is None else w_hold, hold=w_hold is not None)
        rows.append({"date": info.date, "equity": info.equity, "ret": info.ret, "bench_ret": info.bench_ret,
                     "cost": info.cost, "reward": info.reward, "turnover": info.turnover,
                     "stops": len(info.stops), "stage": env.state.ladder.stage,
                     "n_stocks": len([c for c in env.state.hold if c not in env.key_of]),
                     "stock_w": sum(v for k, v in info.weights.items() if k not in SPECIAL)})
    return pd.DataFrame(rows).set_index("date")


def metrics(df: pd.DataFrame) -> dict:
    """연수익·변동성·최대낙폭·초과수익 + 위험 조건(변동성·최대 낙폭 ≤ 기준, 설계서 2.3).
    기준 = env의 평가 기준(bench_ret): upper.eval_benchmark — 2026-11-10부터 KODEX 200 총수익 그냥 보유."""
    r, b = df["ret"], df["bench_ret"]
    yrs = len(r) / 252
    eq = (1 + r).cumprod()
    be = (1 + b).cumprod()
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    bcagr = be.iloc[-1] ** (1 / yrs) - 1
    vol, bvol = r.std() * math.sqrt(252), b.std() * math.sqrt(252)
    mdd, bmdd = (eq / eq.cummax() - 1).min(), (be / be.cummax() - 1).min()
    return {"cagr": cagr, "vol": vol, "mdd": mdd, "excess": cagr - bcagr,
            "bench_cagr": bcagr, "bench_vol": bvol, "bench_mdd": bmdd,
            "risk_ok": bool(vol <= bvol and mdd >= bmdd),
            "turnover_yr": df["turnover"].sum() / yrs, "cost_yr": (df["cost"] / df["equity"].shift(1).fillna(df["equity"].iloc[0])).sum() / yrs,
            "stops_yr": df["stops"].sum() / yrs, "avg_stocks": df["n_stocks"].mean(),
            # 2026-11-26 (24번 3절 3번): 종목 몫 평균, 추적오차(기준 대비 일별 차이의 연 표준편차)
            "stock_w": float(df["stock_w"].mean()) if "stock_w" in df else float("nan"),
            "te": float((r - b).std() * math.sqrt(252))}
