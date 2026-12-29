"""The registered text classifier must accept the same batch as its sklearn pipeline."""

import mlflow
import numpy as np

from cci.training import MODEL_NAME, train_and_register


def test_registered_intent_model_accepts_a_batch_of_strings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    items = [
        {"text_reference": "хочу продлить полис", "label": {"intent": "policy_renewal"}},
        {"text_reference": "хочу подать жалобу", "label": {"intent": "complaint"}},
    ]
    previous = mlflow.get_tracking_uri()
    try:
        result = train_and_register(items, items, uri)
        assert result["promoted"]
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
        assert model.metadata.signature is not None
        batch = np.asarray([item["text_reference"] for item in items])
        assert model.predict(batch).tolist() == [item["label"]["intent"] for item in items]
    finally:
        mlflow.set_tracking_uri(previous)
