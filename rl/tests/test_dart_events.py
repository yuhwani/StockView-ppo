"""공시 분류 (네트워크 없음)."""
from rl.data.dart_events import tone


def test_severe_disclosures_trigger_forced_sell():
    for t in ("횡령ㆍ배임혐의발생", "감사의견거절", "관리종목지정(상장적격성 실질심사 사유)", "회생절차개시신청",
              "부도발생", "영업정지"):
        assert tone(t) == "severe", t


def test_relief_and_corrections_are_not_forced_sells():
    assert tone("상장폐지 사유 해소") is None
    assert tone("회생절차 종결") is None
    assert tone("[정정]횡령ㆍ배임혐의발생") == "bad"


def test_good_bad_and_noise():
    assert tone("단일판매ㆍ공급계약체결") == "good"
    assert tone("주요사항보고서(자기주식취득결정)") == "good"
    assert tone("유상증자결정") == "bad"
    assert tone("기업설명회(IR)개최") is None
