from types import SimpleNamespace

import pytest

from cci.synth.audio import OPERATOR_VOICE, PiperVoices


@pytest.mark.parametrize(("sample_rate", "samples"), [(0, [0.1]), (22050, []), (0, [])])
def test_invalid_speech_fails_before_resampling(tmp_path, monkeypatch, sample_rate, samples):
    import sherpa_onnx

    def generate(text, sid, speed):
        return SimpleNamespace(samples=samples, sample_rate=sample_rate)

    monkeypatch.setattr(sherpa_onnx, "OfflineTts", lambda config: SimpleNamespace(generate=generate))
    voices = PiperVoices(tmp_path)
    with pytest.raises(RuntimeError, match="Piper.*sherpa-onnx") as error:
        voices.synth(OPERATOR_VOICE, "private utterance")
    assert "private utterance" not in str(error.value)
