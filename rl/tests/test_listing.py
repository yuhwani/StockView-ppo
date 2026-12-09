"""종목 목록 — 보통주 필터, 상장폐지 감지 (키움 응답 흉내)."""
import pandas as pd

from rl.data import listing as ls


def item(code, name, market="거래소", mcode="0", audit="정상", up="전기/전자", size="대형주"):
    return {"code": code, "name": name, "listCount": "100", "auditInfo": audit, "regDay": "20000101",
            "lastPrice": "1000", "state": "", "marketCode": mcode, "marketName": market,
            "upName": up, "upSizeName": size, "orderWarning": "0", "kind": "A"}


class FakeCli:
    def __init__(self, by_market):
        self.by_market = by_market

    def call(self, api_id, path, body, key=""):
        return {"list": self.by_market[body["mrkt_tp"]]}, ""


def base(extra_kospi=()):
    kospi = [item("005930", "삼성전자"), item("005935", "삼성전자우"), item("069500", "KODEX 200", "ETF"),
             item("123450", "OO스팩1호"), item("000020", "동화약품", audit="관리종목")] + list(extra_kospi)
    kosdaq = [item(f"{i:05d}0", f"코스닥{i}", "코스닥", "10", size="소형주") for i in range(1000, 2100)]
    return FakeCli({"0": kospi, "10": kosdaq})


def test_common_and_tradable_filters():
    df = ls.fetch_listing(base())
    cs = ls.common_stocks(df)
    assert "005930" in set(cs["Code"]) and not {"005935", "069500", "123450"} & set(cs["Code"])
    assert "000020" in set(cs["Code"]) and "000020" not in set(ls.tradable(cs)["Code"])
    assert df.loc[df["Code"] == "005930", "Marcap"].iloc[0] == 100_000


def test_update_meta_detects_gone(tmp_path):
    ls.update_meta(tmp_path, base(extra_kospi=[item("999990", "사라질회사")]))
    r = ls.update_meta(tmp_path, base())
    assert r["gone"] == ["999990"]
    g = pd.read_parquet(tmp_path / "delisted_detected.parquet")
    assert list(g["code"]) == ["999990"] and g["name"].iloc[0] == "사라질회사"
