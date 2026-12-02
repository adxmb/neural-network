"""Tests the embedder (audio preparation, ONNX session) and the web service.
The tests use a fake speech model, so they are fast and need no model file."""
import json

import numpy as np
import pytest
import soundfile as sf

from accent_recognition.embedder import (SAMPLE_RATE, AudioError, OnnxEmbedder,
                                         prepare_audio, resample)
from accent_recognition.model import NeuralNetwork, Standardiser

ACCENT_FREQS = {"alpha": 220.0, "beta": 440.0, "gamma": 880.0}


def make_dataset(root, speakers_per_accent=6, clips_per_speaker=3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(1.5 * SAMPLE_RATE)) / SAMPLE_RATE
    for accent, freq in ACCENT_FREQS.items():
        folder = root / accent
        folder.mkdir(parents=True)
        for s in range(speakers_per_accent):
            for c in range(clips_per_speaker):
                f = freq * (1 + rng.normal(0, 0.03))
                wave = np.sin(2 * np.pi * f * t) + 0.05 * rng.standard_normal(t.size)
                sf.write(folder / f"spk{s}_{c}.wav", (0.5 * wave).astype(np.float32), SAMPLE_RATE)


class FakeEmbedder:
    """Stands in for the ONNX model. It uses the real audio preparation"""
    dim = None

    def embed_file(self, path):
        audio = prepare_audio(path, max_seconds=8.0)
        spectrum = np.abs(np.fft.rfft(audio))
        peak = np.argmax(spectrum) * SAMPLE_RATE / audio.size
        log_peak = np.log(max(peak, 1.0))
        return np.array([log_peak, log_peak ** 2, 1.0, 0.0])


def embed_dataset(root, embedder):
    paths = sorted(root.glob("*/*.wav"))
    classes = sorted({p.parent.name for p in paths})
    X = np.stack([embedder.embed_file(str(p)) for p in paths])
    y = np.array([classes.index(p.parent.name) for p in paths])
    return X, y, classes, paths


def write_noise(path, seconds, rate=SAMPLE_RATE, channels=1, seed=0):
    rng = np.random.default_rng(seed)
    audio = 0.1 * rng.standard_normal((int(seconds * rate), channels))
    sf.write(str(path), audio.astype(np.float32), rate)


def test_resample_gives_the_right_length():
    audio = np.sin(np.linspace(0, 100, 44100)).astype(np.float32)
    assert resample(audio, 44100).size == 16000
    assert resample(audio, 16000) is audio
    up = resample(np.zeros(8000, dtype=np.float32), 8000)
    assert up.size == 16000


def test_resample_keeps_a_tone():
    rate = 48000
    t = np.arange(rate) / rate
    audio = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    out = resample(audio, rate)
    peak = np.argmax(np.abs(np.fft.rfft(out))) * SAMPLE_RATE / out.size
    assert peak == pytest.approx(1000, abs=2)
    assert np.abs(out).max() == pytest.approx(1.0, abs=0.02)


def test_prepare_audio_cuts_a_long_clip(tmp_path):
    write_noise(tmp_path / "long.wav", 12)
    assert prepare_audio(tmp_path / "long.wav", max_seconds=8).size == 8 * SAMPLE_RATE


def test_prepare_audio_makes_mono_16khz(tmp_path):
    write_noise(tmp_path / "stereo.wav", 2, rate=44100, channels=2)
    audio = prepare_audio(tmp_path / "stereo.wav")
    assert audio.ndim == 1
    assert audio.size == 2 * SAMPLE_RATE
    assert audio.dtype == np.float32


def test_prepare_audio_normalises(tmp_path):
    write_noise(tmp_path / "a.wav", 2)
    audio = prepare_audio(tmp_path / "a.wav", do_normalize=True)
    assert audio.mean() == pytest.approx(0.0, abs=1e-3)
    assert audio.std() == pytest.approx(1.0, abs=1e-2)


def test_prepare_audio_rejects_bad_input(tmp_path):
    write_noise(tmp_path / "short.wav", 0.2)
    with pytest.raises(AudioError):
        prepare_audio(tmp_path / "short.wav")
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    with pytest.raises(AudioError):
        prepare_audio(tmp_path / "bad.wav")


def test_onnx_embedder_runs(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    # A tiny model: the mean of the audio times [1, 2, 3, 4]
    weights = helper.make_tensor("w", TensorProto.FLOAT, [1, 4], [1.0, 2.0, 3.0, 4.0])
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["input_values"], ["m"], axes=[1], keepdims=1),
         helper.make_node("Mul", ["m", "w"], ["out"])],
        "tiny",
        [helper.make_tensor_value_info("input_values", TensorProto.FLOAT, [1, "samples"])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=[weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(tmp_path / "tiny.onnx"))
    (tmp_path / "meta.json").write_text(json.dumps({"sample_rate": 16000, "do_normalize": False}))

    write_noise(tmp_path / "a.wav", 2)
    embedder = OnnxEmbedder(tmp_path / "tiny.onnx", tmp_path / "meta.json")
    assert embedder.dim == 4
    vector = embedder.embed_file(tmp_path / "a.wav")
    expected = prepare_audio(tmp_path / "a.wav").mean() * np.array([1, 2, 3, 4])
    assert vector.shape == (4,)
    assert np.allclose(vector, expected, atol=1e-5)


def test_api_predict(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    make_dataset(tmp_path / "data")
    embedder = FakeEmbedder()
    X, y, classes, paths = embed_dataset(tmp_path / "data", embedder)
    scaler = Standardiser().fit(X)
    net = NeuralNetwork(X.shape[1], 16, len(classes), seed=0)
    net.fit(scaler.transform(X), y, epochs=150, verbose=False)
    model_path = tmp_path / "model.npz"
    net.save(model_path, scaler, classes)

    import accent_recognition.app as app_module
    monkeypatch.setattr(app_module, "MODEL_PATH", str(model_path))
    monkeypatch.setattr(app_module, "load_embedder", lambda: embedder)

    with TestClient(app_module.app) as client:
        assert client.get("/health").json()["classes"] == classes
        page = client.get("/")
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
        assert "Accent Recognition" in page.text
        with open(paths[0], "rb") as f:
            resp = client.post("/predict", files={"file": ("clip.wav", f, "audio/wav")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["accent"] == classes[y[0]]
        assert 0 <= body["confidence"] <= 1
        assert sum(body["probabilities"].values()) == pytest.approx(1.0)

        bad = client.post("/predict", files={"file": ("x.wav", b"not audio", "audio/wav")})
        assert bad.status_code == 400
        empty = client.post("/predict", files={"file": ("x.wav", b"", "audio/wav")})
        assert empty.status_code == 400


def test_api_refuses_a_model_of_the_wrong_size(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    net = NeuralNetwork(80, 8, 3, seed=0)
    scaler = Standardiser().fit(np.random.default_rng(0).standard_normal((10, 80)))
    net.save(tmp_path / "old.npz", scaler, ["a", "b", "c"])

    class Wide:
        dim = 768

    import accent_recognition.app as app_module
    monkeypatch.setattr(app_module, "MODEL_PATH", str(tmp_path / "old.npz"))
    monkeypatch.setattr(app_module, "load_embedder", lambda: Wide())
    with pytest.raises(RuntimeError, match="expects 80 values"):
        with TestClient(app_module.app):
            pass


def test_final_mode_with_embeddings(tmp_path):
    import subprocess
    import sys

    rng = np.random.default_rng(0)
    classes = ["alpha", "beta", "gamma"]
    vectors, labels, groups = [], [], []
    for k, name in enumerate(classes):
        for s in range(6):
            for c in range(3):
                vectors.append(rng.normal(k, 1.0, 8))
                labels.append(k)
                groups.append(f"{name}/spk{s}")
    features = tmp_path / "emb.npz"
    np.savez(features, embeddings=np.array(vectors)[:, None, :], y=np.array(labels),
             groups=np.array(groups), paths=np.array(["x.wav"] * len(labels)),
             classes=json.dumps(classes), model="fake model")
    out, metrics = tmp_path / "m.npz", tmp_path / "m.json"
    subprocess.run([sys.executable, "scripts/train.py", "--features-file", str(features),
                    "--layer", "0", "--final", "--epochs", "5", "--out", str(out),
                    "--metrics", str(metrics), "--cv-metrics", str(tmp_path / "none.json")],
                   check=True)
    net, scaler, loaded = NeuralNetwork.load(out)
    assert loaded == classes
    assert net.W1.shape[0] == 8
    assert json.loads(metrics.read_text())["features"].startswith("fake model")