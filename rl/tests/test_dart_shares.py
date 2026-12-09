"""dart_shares: 작년 사업보고서를 끝내 안 내는 종목(상장폐지 등)을 매일 밤 다시 부르지 않는다 (11-28)."""
import datetime as dt

import rl.data.dart_shares as ds


class FakeDart:
    calls = 0

    def __init__(self, meta_dir=None):
        FakeDart.calls = 0

    def corp_map(self):
        return {"000010": "C1"}

    def get(self, ep, **kw):
        FakeDart.calls += 1
        self.calls = FakeDart.calls
        return {"status": "013"}                         # 자료 없음


def _run(tmp_path, monkeypatch, month):
    class D(dt.date):
        @classmethod
        def today(cls):
            return dt.date(2026, month, 15)
    monkeypatch.setattr(ds, "Dart", FakeDart)
    monkeypatch.setattr(ds, "date", D)
    monkeypatch.setattr(ds, "FIRST_YEAR", 2025)          # 작년(2025)만
    return ds.collect(tmp_path, ["000010"], budget=1000)


def test_gives_up_on_last_year_after_max_tries(tmp_path, monkeypatch):
    for i in range(ds.MAX_TRIES - 1):
        assert _run(tmp_path, monkeypatch, 11)["left"] == 1
    assert _run(tmp_path, monkeypatch, 11)["left"] == 0
    assert _run(tmp_path, monkeypatch, 11)["fetched"] == 0   # 더는 부르지 않음


def test_does_not_count_tries_before_filing_deadline(tmp_path, monkeypatch):
    for _ in range(ds.MAX_TRIES + 2):                    # 1~4월은 사업보고서가 아직 없을 수 있다
        assert _run(tmp_path, monkeypatch, 2)["left"] == 1


def test_is_common_accepts_label_variants():
    from rl.data.dart_shares import is_common
    assert is_common("보통주") and is_common("의결권 있는 주식\n(보통주)") and is_common("보통주식")
    assert not is_common("의결권 없는 주식\n(우선주)") and not is_common("합계") and not is_common("우선주")
