"""상위 정책 네트워크와 행동 분포 (설계서 7.3절, 9.1절 — v1: 윈도우 없음, Attention 1층).

행동 = ① 종목 점수 s_i로 K개 선택(Gumbel-Top-K, Plackett–Luce 로그확률)
       ② 선택 K개 + KOSPI200 ETF + 단기채 ETF + 현금에 Dirichlet(α) 비중
       ③ 상한 사영·방패는 환경이 적용(결정적, 로그확률 밖)
시작점: v1은 ETF α 바이어스를 크게(초기 ≈ ETF 77%). 2026-11-06부터 종목 위주로 시작
(etf_bias 0, stock_bias 0 → 종목 약 79%, ETF 약 15%)하고 환경이 ETF를 etf_max(30%)로 자른다.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F_

N_SPECIAL = 3          # ETF, BOND, CASH


def torch_prior(X: torch.Tensor, beta: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    """팩터 기본 점수 (rl.agent.prior): X [B,N,F+1] 순위(결측 0.5), beta [F+1], pad [B,N]
    → 후보(pad 아님) 안에서 표준화한 점수 [B,N] (pad 자리는 0)."""
    p = ((X - 0.5) * beta).sum(-1)
    keep = (~pad).float()
    n = keep.sum(1, keepdim=True).clamp(min=1.0)
    mu = (p * keep).sum(1, keepdim=True) / n
    var = (((p - mu) ** 2) * keep).sum(1, keepdim=True) / n
    return ((p - mu) / var.sqrt().clamp(min=1e-6)) * keep


class UpperNet(nn.Module):
    def __init__(self, n_feat: int, n_hold: int, n_market: int, n_global: int, d: int = 64,
                 heads: int = 4, etf_bias: float = 3.0, stock_bias: float = -2.0, stock_ctx: bool = True,
                 prior_beta: list[float] | None = None, prior_scale: float = 2.0, resid_cap: float = 2.0):
        super().__init__()
        # 방법 B (2026-11-12, rl.agent.prior): 종목 점수 = prior_scale × 팩터 기본 점수 + resid_cap × tanh(신경망 / resid_cap).
        # prior_beta None이면 예전 그대로(신경망 점수만). 가중치는 저장하지 않고(persistent=False) args에서 다시 만든다
        self.prior_scale, self.resid_cap = float(prior_scale), float(resid_cap)
        if prior_beta is not None:
            self.register_buffer("pbeta", torch.tensor(prior_beta, dtype=torch.float32), persistent=False)
        else:
            self.pbeta = None
        # stock_ctx=False (2026-11-10, r3~): 종목 점수·비중은 종목 횡단면 특성·보유 상태로만 정한다.
        # 시장·계좌 정보(M, G)는 ETF·채권·현금 비중과 가치에만 쓴다 — 시장 상태로 '시기'를 알아보고
        # 그때 오른 종목을 외우는 과최적화를 막는다. 옛 체크포인트(인자 없음)는 True로 그대로 동작.
        self.stock_ctx = stock_ctx
        self.enc = nn.Sequential(nn.Linear(n_feat + n_hold, d), nn.ReLU(), nn.Linear(d, d))
        self.ctx = nn.Sequential(nn.Linear(n_market + n_global, d), nn.ReLU(), nn.Linear(d, d))
        self.att = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True)
        self.score = nn.Linear(d, 1)
        self.alpha = nn.Linear(d, 1)
        self.alpha_sp = nn.Linear(2 * d, N_SPECIAL)
        self.value = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        # Dirichlet 집중도 배율 (학습됨). 크게 시작 → 샘플 비중이 평균 근처 → 탐색 잡음으로 인한 매매 비용이 작다
        self.log_conc = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(30.0)))))
        for lin in (self.score, self.alpha, self.alpha_sp):           # 마지막 층 작게
            nn.init.uniform_(lin.weight, -1e-3, 1e-3)
            nn.init.zeros_(lin.bias)
        with torch.no_grad():
            self.alpha_sp.bias[0] = etf_bias                          # 3.0이면 ETF 초기 비중 약 77%
            self.alpha_sp.bias[1:] = -2.0                             # 단기채·현금은 작게
            self.alpha.bias.fill_(stock_bias)                         # 종목 α 시작값

    def forward(self, X, H, M, G, pad):
        """X [B,N,F], H [B,N,h], M [B,m], G [B,g], pad [B,N] (True = 빈 자리)."""
        c = self.ctx(torch.cat([M, G], dim=-1))                      # [B,d]
        z = self.enc(torch.cat([X, H], dim=-1))
        if self.stock_ctx:
            z = z + c[:, None, :]
        all_pad = pad.all(dim=1)
        pad_ = pad.clone()
        pad_[all_pad, 0] = False                                      # 후보 0개 날 NaN 방지
        z = self.att(z, src_key_padding_mask=pad_)
        keep = (~pad).float()[..., None]
        pooled = (z * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        h = torch.cat([pooled, c], dim=-1)
        s = self.score(z).squeeze(-1)
        if self.pbeta is not None:
            s = self.prior_scale * torch_prior(X, self.pbeta, pad) + self.resid_cap * torch.tanh(s / self.resid_cap)
        s = s.masked_fill(pad, float("-inf"))
        conc = self.log_conc.exp()
        a_st = (F_.softplus(self.alpha(z).squeeze(-1)) + 1e-3) * conc
        a_sp = (F_.softplus(self.alpha_sp(h)) + 1e-3) * conc
        return s, a_st, a_sp, self.value(h).squeeze(-1)


def pl_logprob(s: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """Plackett–Luce: 선택 순서대로 log softmax(남은 것 중). s [B,N] (−inf = 불가), sel [B,K] (−1 = 없음)."""
    B, K = sel.shape
    lp = torch.zeros(B, device=s.device)
    avail = torch.isfinite(s)
    for k in range(K):
        idx = sel[:, k]
        ok = idx >= 0
        logits = s.masked_fill(~avail, float("-inf"))
        lse = torch.logsumexp(logits, dim=1)
        pick = logits.gather(1, idx.clamp(min=0)[:, None]).squeeze(1)
        lp = lp + torch.where(ok & torch.isfinite(lse), pick - lse, torch.zeros_like(lp))
        avail = avail.clone()
        avail[ok, idx[ok]] = False
    return lp


def sample_action(s, a_st, a_sp, K: int, deterministic: bool = False):
    """→ sel [B,K] (−1 패딩), w [B,K+3] (선택 종목 K개 … ETF, BOND, CASH), alpha [B,K+3]."""
    B, N = s.shape
    n_ok = torch.isfinite(s).sum(1)
    if deterministic:
        g = s
    else:
        u = torch.rand_like(s).clamp(1e-9, 1 - 1e-9)
        g = s - torch.log(-torch.log(u))
    kk = min(K, N)
    top = g.topk(kk, dim=1).indices if kk > 0 else torch.zeros(B, 0, dtype=torch.long, device=s.device)
    sel = torch.full((B, K), -1, dtype=torch.long, device=s.device)
    rank = torch.arange(kk, device=s.device)[None, :].expand(B, kk)
    sel[:, :kk] = torch.where(rank < n_ok[:, None], top, torch.full_like(top, -1))
    alpha = dir_alpha(a_st, a_sp, sel)
    w = alpha / alpha.sum(1, keepdim=True) if deterministic else torch.distributions.Dirichlet(alpha).sample()
    return sel, w, alpha


def dir_alpha(a_st, a_sp, sel):
    """선택 안 된 칸(−1, 후보가 K개 미만인 날)은 α=1 고정 — 그 칸 비중은 환경에 넘길 때 현금으로 보낸다
    (결정적 후처리라 로그확률에 영향 없음, α를 아주 작게 두면 log_prob 분산이 커진다)."""
    g = a_st.gather(1, sel.clamp(min=0))
    g = torch.where(sel >= 0, g, torch.ones_like(g))          # 빈 칸 비중은 현금으로 (to_weights)
    return torch.cat([g, a_sp], dim=1)


def logprob(s, a_st, a_sp, sel, w):
    alpha = dir_alpha(a_st, a_sp, sel)
    d = torch.distributions.Dirichlet(alpha)
    return pl_logprob(s, sel) + d.log_prob(w.clamp(min=1e-6) / w.clamp(min=1e-6).sum(1, keepdim=True)), d.entropy()
