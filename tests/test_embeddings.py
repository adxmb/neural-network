"""Tests for reading embeddings from a file"""
import json

import numpy as np
import pytest

from accent_recognition.embeddings import load_embeddings


def make_file(path):
    rng = np.random.default_rng(0)
    classes = ["alpha", "beta", "gamma"]
    y = np.array([0, 0, 1, 1, 2, 2])
    groups = np.array(["alpha/s1", "alpha/s2", "beta/s1", "beta/s2", "gamma/s1", "gamma/s2"])
    embeddings = rng.standard_normal((6, 4, 5)).astype(np.float32)  # 6 clips, 4 layers, 5 values
    np.savez(path, embeddings=embeddings, y=y, groups=groups, paths=groups,
             classes=json.dumps(classes))
    return embeddings


def test_picks_one_layer(tmp_path):
    emb = make_file(tmp_path / "e.npz")
    X, y, groups, classes = load_embeddings(tmp_path / "e.npz", layer=2)
    assert X.shape == (6, 5)
    assert np.allclose(X, emb[:, 2, :])
    assert classes == ["alpha", "beta", "gamma"]
    assert list(y) == [0, 0, 1, 1, 2, 2]
    assert groups[0] == "alpha/s1"


def test_keeps_only_the_accents_that_you_choose(tmp_path):
    emb = make_file(tmp_path / "e.npz")
    X, y, groups, classes = load_embeddings(tmp_path / "e.npz", layer=1, accents=["gamma", "alpha"])
    assert classes == ["alpha", "gamma"]  # sorted, like the folders in build_dataset
    assert list(y) == [0, 0, 1, 1]  # the labels start at 0 again
    assert list(groups) == ["alpha/s1", "alpha/s2", "gamma/s1", "gamma/s2"]
    assert np.allclose(X, emb[[0, 1, 4, 5], 1, :])


def test_rejects_a_bad_layer_and_an_unknown_accent(tmp_path):
    make_file(tmp_path / "e.npz")
    with pytest.raises(ValueError, match="layer"):
        load_embeddings(tmp_path / "e.npz", layer=4)
    with pytest.raises(ValueError, match="unknown accents"):
        load_embeddings(tmp_path / "e.npz", layer=0, accents=["delta"])