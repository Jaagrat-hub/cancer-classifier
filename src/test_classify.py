import classify


def test_labels_are_binary_and_malignant_is_minority():
    X, y, names = classify.load_data()
    assert set(y.tolist()) == {0, 1}
    assert X.shape[0] == len(y) == 569
    assert len(names) == X.shape[1] == 30
    assert y.sum() == 212  # 212 malignant samples in the dataset


def test_every_real_model_beats_the_baseline():
    results, *_ = classify.run()
    base = results["baseline (always majority class)"]["test_accuracy"]
    for name, r in results.items():
        if not name.startswith("baseline"):
            assert r["test_accuracy"] > base + 0.2, name
