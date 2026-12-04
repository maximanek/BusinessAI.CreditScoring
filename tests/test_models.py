from creditscoring.data import FEATURES
from creditscoring.models import MODEL_NAMES, load_models, predict_default_proba


def test_models_beat_rules(trained):
    auc = trained[1]["test_auc"]
    assert min(auc["lightgbm"], auc["logreg"]) > auc["rules"] > 0.6


def test_saved_models_predict_probabilities(trained, data):
    models_dir, metadata = trained
    assert metadata["features"] == FEATURES
    models = load_models(models_dir)
    assert set(models) == set(MODEL_NAMES)
    for model in models.values():
        p = predict_default_proba(model, data.head(50))
        assert p.shape == (50,)
        assert ((p >= 0) & (p <= 1)).all()
