import pytest

pytest.importorskip("localdesk")

from cci.nlp.intent import LABELS  # noqa: E402
from cci.nlp.localdesk_intent import LocaldeskIntent  # noqa: E402

WORDS = {
    "claim_auto": ["авария машина", "дтп бампер", "помяли автомобиль", "разбили фару"],
    "claim_property": ["залило квартиру", "пожар в доме", "украли технику", "затопили соседи"],
    "payment_status": ["где моя выплата", "статус выплаты", "когда придут деньги", "выплата задерживается"],
    "policy_renewal": ["продлить полис", "заканчивается страховка", "остаться на год", "новый полис"],
    "policy_cancellation": ["расторгнуть договор", "отказаться от полиса", "вернуть премию", "прекратить страховку"],
    "data_change": ["сменить адрес", "новый телефон", "добавить водителя", "изменить данные"],
    "complaint": ["хочу пожаловаться", "недоволен сроками", "сумма слишком мала", "претензия к сервису"],
    "document_request": ["копия полиса", "справка о выплате", "нужен документ", "решение по убытку"],
    "general_info": ["что покрывает", "какая франшиза", "какие сроки", "какие документы нужны"],
}


def test_localdesk_adapter_trains_with_repeated_templates_and_abstains(tmp_path):
    texts, labels = [], []
    for lab, phrases in WORDS.items():
        for p in phrases[:3]:
            texts += [f"здравствуйте {p}"] * 4  # repeated template openings, as in the corpus
            labels += [lab] * 4
    dev = [f"добрый день {WORDS[lab][3]}" for lab in LABELS]
    model = LocaldeskIntent(workdir=tmp_path).fit(texts, labels, dev, list(LABELS))
    pred, probs = model.predict_proba(["здравствуйте залило квартиру"])
    assert pred[0] == "claim_property" and abs(probs.sum() - 1.0) < 1e-6
    decisions = model.decide(["здравствуйте залило квартиру", "просто вопрос"])
    assert {d["action"] for d in decisions} <= {"route", "review"}
    assert model.report["run_id"] and (tmp_path / "registry").exists()


def test_evaluation_captures_localdesk_version():
    from importlib.metadata import version

    from cci.eval.report import manifest

    assert manifest()["packages"]["localdesk"] == version("localdesk")


@pytest.mark.parametrize("recorded", ["0.3.2", None])
def test_report_uses_the_evaluated_localdesk_version(tmp_path, recorded):
    import json

    from cci.eval.report import build_report

    payload = {
        "manifest": {"packages": {"localdesk": recorded} if recorded else {}},
        "distinct_openings": {"dev": 27, "test": 27},
        "models": {},
        "localdesk": {"selective_default_thresholds": {}},
    }
    (tmp_path / "intent_openings.json").write_text(json.dumps(payload), encoding="utf-8")
    report = build_report(tmp_path).read_text(encoding="utf-8")
    expected = recorded or "version not recorded"
    assert f"localdesk ({expected}) trained" in report
