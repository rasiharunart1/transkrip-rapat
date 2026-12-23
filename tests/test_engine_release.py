from engine import Engine


def test_release_models_clears_cache():
    Engine._model_cache[("small", "cpu")] = object()
    Engine.release_models()
    assert Engine._model_cache == {}
