"""운용 모델 선택·고정 (설계서 2.3절, 9.7절 단순판).

    venv-train\\Scripts\\python.exe -m rl.agent.select            # 후보 목록과 지금 고정된 모델
    venv-train\\Scripts\\python.exe -m rl.agent.select --pin auto  # 규칙대로 다시 골라 고정 (모델 교체)
    venv-train\\Scripts\\python.exe -m rl.agent.select --pin s30_l01   # 특정 run의 best.pt로 고정

선택 규칙
1. 후보 = models/upper_ppo/*/best.pt 중 지금 설정과 같은 ETF 상한(upper.action.etf_max)으로 학습한 것
2. 통과 = 검증(2023-24) 세 시드 모두 위험 조건(변동성·최대 낙폭 ≤ KOSPI200) & 'KODEX 200만 보유'보다 평균 연수익이 높음
3. 통과한 것 중 **가장 작은 λ**(하락 벌점), 같으면 KODEX 200 대비 초과가 큰 것 (2.3절)
4. 통과가 없으면: 모의는 점수 최고 모델(gate_pass=False, trader가 🚨 경고) / 실계좌는 None → RL 미사용

    venv-train\Scripts\python.exe -m rl.agent.select --rollback  # 바로 전 운용 모델로 되돌림 (수동)
    venv-train\Scripts\python.exe -m rl.agent.select --propose r4_l0  # 교체 후보로 (승인 흐름, 2026-11-11)

교체 흐름 (2026-11-11): 후보(_live/candidate.*) → trader가 모의면 바로 / 실계좌면 텔레그램 승인(무응답 = 보류)
→ accept_candidate로 고정 → trader가 10거래일 점진 교체 → 60거래일 자동 되돌리기 감시. --pin은 사람이 직접 하는 즉시 교체.

이력: 고정·되돌리기마다 models/upper_ppo/model_registry.jsonl 에 한 줄(재검증 7단계 1차, 2026-11-10).
되돌리기용으로 바로 전 운용 모델을 _live/prev_model.pt · prev_meta.json 에 남긴다.

고정: 고른 best.pt를 models/upper_ppo/_live/model.pt 로 **복사**한다. 야간 학습이 run의 best.pt를 바꿔도
운용 모델은 바뀌지 않는다. 바꾸려면 --pin 으로 직접 다시 고정한다.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch

LIVE_DIR = "_live"


def _ev(ck: dict) -> dict:
    return ck.get("eval") or {}


def describe(f: Path, ck: dict) -> dict:
    ev, args = _ev(ck), ck.get("args") or {}
    return {"run": f.parent.name, "update": ck.get("update"), "lambda": args.get("lambda_down"),
            "etf_max": args.get("etf_max"), "feats": args.get("feats", "v1"),
            "val_vs_etf_mean": ev.get("val_vs_etf_mean"), "val_excess_mean": ev.get("val_excess_mean"),
            "val_risk_ok_all": ev.get("val_risk_ok_all"), "gate_pass": bool(ev.get("val_gate_pass")),
            "val_scheme": args.get("val_scheme", "1win"), "path": str(f)}


def scheme_note(scheme: str | None) -> str:
    """검증 방식이 지금 기준(2win_tr)과 다르면 표에 붙일 주의 문구 (2026-11-17: s30이 '통과'로 보이던 오해 방지)."""
    return {"1win": " ⚠ 2019-20을 학습에 씀 — 점수 비교 불가",
            "2win": " ⚠ 옛 기준(같은 환경 'ETF만', 2019-20에 연 −14%p 낮음) — KODEX 200 총수익 대비 아님"}.get(scheme or "1win", "")


# nightly 실험 대기열 run 이름(e5_ladnone, wf_2018 …). 설정이 운용과 달라(사다리 없음 등) 자동 교체되면 안 된다
_EXPERIMENT_RUN = re.compile(r"^(e\d+|wf)_")


def gen_of(ck: dict) -> int:
    """모델 세대: 2 = 옛 방식(종목 점수에 시장 정보, 가격지수 보상), 3 = r3~(종목 특성만, KODEX 200 보상)."""
    return int((ck.get("args") or {}).get("gen", 2))


def candidates(models: Path, etf_max: float | None, scheme: str | None = None,
               min_gen: int | None = None) -> list[tuple[Path, dict]]:
    out = []
    for f in sorted(models.glob("upper_ppo/*/best.pt")):
        if f.parent.name.startswith(("smoke", "_")) or _EXPERIMENT_RUN.match(f.parent.name):
            continue                                  # 재검증 실험(e5_*, wf_* …)은 운용 후보가 아니다
        ck = torch.load(f, map_location="cpu")
        args = ck.get("args") or {}
        if "val_vs_etf_mean" not in _ev(ck):
            continue                                  # 옛 기준(가격지수 대비)으로 고른 best — 비교 불가
        if scheme is not None and args.get("val_scheme", "1win") != scheme:
            continue                                  # 검증 방식이 다르면(1구간 vs 2구간) 점수를 비교할 수 없다
        if min_gen is not None and gen_of(ck) < min_gen:
            continue
        if (args.get("etf_max") is None) != (etf_max is None) or (
                etf_max is not None and abs(float(args["etf_max"]) - float(etf_max)) > 1e-9):
            continue
        out.append((f, ck))
    return out


def choose(cands: list[tuple[Path, dict]], allow_unvalidated: bool) -> tuple[Path, dict] | None:
    passed = [(f, ck) for f, ck in cands if _ev(ck).get("val_gate_pass")]
    if passed:
        return min(passed, key=lambda x: (float((x[1].get("args") or {}).get("lambda_down", 0.0)),
                                          -float(_ev(x[1])["val_vs_etf_mean"])))
    if allow_unvalidated and cands:
        def score(x):
            ev = _ev(x[1])
            return float(ev["val_vs_etf_mean"]) - (0.0 if ev.get("val_risk_ok_all") else 1.0)
        return max(cands, key=score)
    return None


def live_paths(models: Path) -> tuple[Path, Path]:
    d = models / "upper_ppo" / LIVE_DIR
    return d / "model.pt", d / "meta.json"


def registry_path(models: Path) -> Path:
    return models / "upper_ppo" / "model_registry.jsonl"


def _record(models: Path, event: str, meta: dict, prev: dict | None) -> None:
    row = {"at": datetime.now().isoformat(timespec="seconds"), "event": event, "model": meta.get("model"),
           "prev": (prev or {}).get("model"), "why": meta.get("why"),
           **{k: meta.get(k) for k in ("run", "update", "lambda", "feats", "val_scheme", "gen", "gate_pass",
                                       "val_vs_etf_mean", "val_risk_ok_all") if k in meta}}
    with open(registry_path(models), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _keep_prev(models: Path) -> dict | None:
    """지금 운용 모델을 prev_* 로 복사해 둔다(되돌리기용). 지금 meta 반환."""
    mp, jp = live_paths(models)
    if not (mp.exists() and jp.exists()):
        return None
    shutil.copy2(mp, mp.with_name("prev_model.pt"))
    shutil.copy2(jp, jp.with_name("prev_meta.json"))
    return json.loads(jp.read_text("utf-8"))


def rollback(models: Path, why: str = "수동 되돌리기") -> dict | None:
    """바로 전 운용 모델로 되돌린다(지금 모델과 자리를 바꿈 → 한 번 더 하면 원래대로). 없으면 None."""
    mp, jp = live_paths(models)
    pm, pj = mp.with_name("prev_model.pt"), jp.with_name("prev_meta.json")
    if not (pm.exists() and pj.exists() and mp.exists()):
        return None
    cur = json.loads(jp.read_text("utf-8"))
    for a, b in ((mp, pm), (jp, pj)):
        tmp = a.with_suffix(".swap")
        shutil.copy2(a, tmp)
        shutil.copy2(b, a)
        tmp.replace(b)
    meta = json.loads(jp.read_text("utf-8"))
    meta["why"] = why
    meta["rolled_back_at"] = datetime.now().isoformat(timespec="seconds")
    jp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    _record(models, "rollback", meta, cur)
    return meta


def pin(models: Path, f: Path, ck: dict, why: str) -> dict:
    mp, jp = live_paths(models)
    mp.parent.mkdir(parents=True, exist_ok=True)
    prev = _keep_prev(models)
    tmp = mp.with_suffix(".tmp")
    shutil.copy2(f, tmp)
    tmp.replace(mp)
    meta = {**describe(f, ck), "pinned_at": datetime.now().isoformat(timespec="seconds"), "why": why}
    meta["model"] = f"{meta['run']}@u{meta['update']}"
    jp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    _record(models, "pin", meta, prev)
    return meta


def candidate_paths(models: Path) -> tuple[Path, Path]:
    d = models / "upper_ppo" / LIVE_DIR
    return d / "candidate.pt", d / "candidate.json"


def propose(models: Path, f: Path, ck: dict, why: str) -> dict:
    """교체 후보로 올린다(아직 고정 안 함). trader가 보고 모의면 바로, 실계좌면 텔레그램 승인 뒤 accept_candidate.
    best.pt는 야간 학습이 바꿀 수 있어 후보 시점 그대로 복사해 둔다. 후보는 하나 — 새로 올리면 앞의 것을 바꾼다."""
    cp, cj = candidate_paths(models)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    shutil.copy2(f, tmp)
    tmp.replace(cp)
    meta = {**describe(f, ck), "proposed_at": datetime.now().isoformat(timespec="seconds"), "why": why}
    meta["model"] = f"{meta['run']}@u{meta['update']}"
    cj.write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    live = load_live(models)
    _record(models, "propose", meta, live[1] if live else None)
    return meta


def accept_candidate(models: Path, why: str) -> dict | None:
    """후보를 운용 모델로 고정(지금 모델은 prev_*로). 후보가 없으면 None."""
    cp, cj = candidate_paths(models)
    if not (cp.exists() and cj.exists()):
        return None
    mp, jp = live_paths(models)
    prev = _keep_prev(models)
    tmp = mp.with_suffix(".tmp")
    shutil.copy2(cp, tmp)
    tmp.replace(mp)
    meta = json.loads(cj.read_text("utf-8"))
    meta.update({"pinned_at": datetime.now().isoformat(timespec="seconds"), "why": f"{meta.get('why')} → {why}"})
    jp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    cp.unlink()
    cj.unlink()
    _record(models, "pin", meta, prev)
    return meta


def drop_candidate(models: Path, why: str) -> dict | None:
    """후보 취소(거부·무응답 보류). 이력에 남긴다."""
    cp, cj = candidate_paths(models)
    if not cj.exists():
        return None
    meta = json.loads(cj.read_text("utf-8"))
    meta["why"] = why
    live = load_live(models)
    _record(models, "drop", meta, live[1] if live else None)
    cp.unlink(missing_ok=True)
    cj.unlink()
    return meta


def dropped(models: Path) -> set[str]:
    """이력에서 후보 취소(거부·무응답 보류)된 모델 이름들."""
    f = registry_path(models)
    if not f.exists():
        return set()
    rows = [json.loads(x) for x in f.read_text("utf-8").splitlines() if x.strip()]
    return {r["model"] for r in rows if r.get("event") == "drop"}


def load_live(models: Path) -> tuple[dict, dict] | None:
    """(체크포인트, meta) — 고정된 모델이 없으면 None."""
    mp, jp = live_paths(models)
    if not (mp.exists() and jp.exists()):
        return None
    return torch.load(mp, map_location="cpu"), json.loads(jp.read_text("utf-8"))


def upgrade_if_better_scheme(models: Path, cfg: dict) -> dict | None:
    """고정 모델이 옛 검증 방식이고, 지금 방식(rl_select.val_scheme)으로 **통과한** 모델이 생겼으면 그것으로 바꾼다.
    통과 모델이 없으면 바꾸지 않는다(검증된 옛 모델을 미검증 새 모델로 바꾸지 않는다). 바꿨으면 새 meta."""
    sel = cfg["upper"].get("rl_select", {})
    if not sel.get("auto_upgrade", True):                  # 2026-11-11: 관문 재설계(2차 검토) 전까지 자동 교체 정지
        return None
    scheme, min_gen = sel.get("val_scheme"), sel.get("gen")
    live = load_live(models)
    if live:
        same_scheme = scheme is None or (live[0].get("args") or {}).get("val_scheme", "1win") == scheme
        new_enough = min_gen is None or gen_of(live[0]) >= int(min_gen)
        if same_scheme and new_enough:
            return None
    cands = candidates(models, cfg["upper"]["action"].get("etf_max"), scheme, min_gen)
    pick = choose(cands, allow_unvalidated=False)
    if pick is None:
        return None
    tag = f"{pick[0].parent.name}@u{pick[1].get('update')}"
    cj = candidate_paths(models)[1]
    if cj.exists() and json.loads(cj.read_text("utf-8")).get("model") == tag:
        return None                                       # 이미 후보로 올라 승인 대기
    if tag in dropped(models):
        return None                                       # 한 번 거부·보류된 모델은 다시 올리지 않는다(매일 밤 재요청 방지)
    # 2026-11-11: 바로 고정하지 않고 후보로 — trader가 모의면 바로, 실계좌면 텔레그램 승인 뒤 고정(점진 교체)
    return propose(models, pick[0], pick[1], f"자동 교체 후보: 새 방식(검증 {scheme}, 세대 {min_gen}) 통과 모델")


def ensure_live(models: Path, cfg: dict, mode: str) -> tuple[dict, dict, bool]:
    """고정 모델을 돌려준다. 없으면 규칙대로 골라 고정. 반환 (체크포인트, meta, 이번에 새로 고정했는지).

    실계좌에서는 검증 통과 모델만 쓴다 — 고정된 모델이 미통과면 거부한다."""
    got = load_live(models)
    new = False
    if got is None:
        allow = mode != "real" and bool(cfg["upper"].get("rl_select", {}).get("mock_allow_unvalidated", True))
        sel = cfg["upper"].get("rl_select", {})
        pick = choose(candidates(models, cfg["upper"]["action"].get("etf_max"), sel.get("val_scheme"),
                                 sel.get("gen")), allow)
        if pick is None:
            raise SystemExit("고정할 모델 없음 — 지금 설정(ETF 상한)으로 학습·검증된 best.pt가 없거나, 실계좌인데 통과 모델이 없음")
        pin(models, pick[0], pick[1], "auto (처음 고정)")
        got, new = load_live(models), True
    ck, meta = got
    if mode == "real" and not meta.get("gate_pass"):
        raise SystemExit(f"실계좌: 고정 모델 {meta.get('model')}이 검증을 통과하지 못함 — RL 미사용")
    return ck, meta, new


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from rl.config import load_config
    from rl.paths import resolve_paths
    ap = argparse.ArgumentParser(description="운용 RL 모델 목록·고정")
    ap.add_argument("--pin", help="auto = 규칙대로 다시 고름 / run 이름 = 그 run의 best.pt")
    ap.add_argument("--mode", default="mock", choices=["mock", "real"])
    ap.add_argument("--upgrade", action="store_true",
                    help="고정 모델이 옛 검증 방식이면, 새 방식 통과 모델이 있을 때만 교체 (야간 작업 끝에 실행)")
    ap.add_argument("--rollback", action="store_true", help="바로 전 운용 모델로 되돌림")
    ap.add_argument("--propose", help="run 이름 → 그 run의 best.pt를 교체 후보로 (trader가 승인 흐름으로 고정)")
    ap.add_argument("--accept-candidate", action="store_true", help="후보를 운용 모델로 고정 (trader가 승인 뒤 부름)")
    ap.add_argument("--drop-candidate", action="store_true", help="후보 취소 (trader가 거부·무응답 때 부름)")
    ap.add_argument("--why", default="수동", help="되돌리기 사유 (이력에 남음, trader 자동 되돌리기가 넘김)")
    a = ap.parse_args()
    cfg = load_config()
    models = resolve_paths(cfg).models
    if a.accept_candidate or a.drop_candidate:
        meta = accept_candidate(models, a.why) if a.accept_candidate else drop_candidate(models, a.why)
        print("→", "고정:" if a.accept_candidate else "취소:", meta["model"] if meta else "후보 없음")
        return 0 if meta else 1
    if a.rollback:
        meta = rollback(models, a.why)
        print("→ 되돌림:", meta["model"] if meta else "없음 (전 모델 기록 없음)")
        return 0 if meta else 1
    etf_max = cfg["upper"]["action"].get("etf_max")
    cands = candidates(models, etf_max)
    print(f"후보 (ETF 상한 {etf_max}):")
    for f, ck in cands:
        d = describe(f, ck)
        print(f"  {d['run']:<12} u{d['update']:<5} λ={d['lambda']} 특성 {d['feats']} · KODEX200 대비 "
              f"{(d['val_vs_etf_mean'] or 0):+.2%} · 위험 {'✅' if d['val_risk_ok_all'] else '❌'} · "
              f"{'통과' if d['gate_pass'] else '미통과'}{scheme_note(d.get('val_scheme'))}")
    live = load_live(models)
    print("고정:", json.dumps(live[1], ensure_ascii=False) if live else "없음")
    if a.upgrade:
        if not cfg["upper"].get("rl_select", {}).get("auto_upgrade", True):
            print("→ 자동 교체 꺼짐 (configs upper.rl_select.auto_upgrade) — 수동: --pin <run>")
            return 0
        meta = upgrade_if_better_scheme(models, cfg)
        print("→ 교체:", meta["model"] if meta else "없음 (통과한 새 방식 모델 없음 또는 이미 새 방식)")
        return 0
    if a.propose:
        pick = next(((f, ck) for f, ck in cands if f.parent.name == a.propose), None)
        if pick is None:
            print("후보로 올릴 모델 없음")
            return 1
        meta = propose(models, pick[0], pick[1], f"수동 --propose {a.propose}")
        print("→ 교체 후보:", meta["model"], "— trader가 모의면 바로, 실계좌면 텔레그램 승인 뒤 점진 교체")
        return 0
    if a.pin:
        if a.pin == "auto":
            allow = a.mode != "real" and bool(cfg["upper"].get("rl_select", {}).get("mock_allow_unvalidated", True))
            pick = choose(cands, allow)
        else:
            pick = next(((f, ck) for f, ck in cands if f.parent.name == a.pin), None)
        if pick is None:
            print("고정할 모델 없음")
            return 1
        meta = pin(models, pick[0], pick[1], f"수동 --pin {a.pin}")
        print("→ 새로 고정:", meta["model"], "(통과)" if meta["gate_pass"] else "(검증 미통과)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
