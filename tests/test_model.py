from src.train import load_data, train_model

def test_data_shapes():
    X, y = load_data()
    assert X.shape[0] == len(y)
    assert X.shape[1] == 4

def test_model_quality():
    acc = train_model()
    assert acc >= 0.9
