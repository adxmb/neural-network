"""Turn one audio clip into one embedding vector, with the ONNX speech model.

This file must not import PyTorch, Transformers or librosa. The web service
needs to stay small. onnxruntime is imported inside OnnxEmbedder, so the tests
can run without it.
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
MIN_SECONDS = 0.5
MAX_SECONDS = 8.0


class AudioError(ValueError):
    """The audio cannot be used (wrong format, too short, and so on)"""


def resample(audio, rate, target=SAMPLE_RATE):
    """Change the sample rate. Uses the spectrum, so it needs only numpy"""
    if rate == target:
        return audio
    n_old = audio.size
    n_new = int(round(n_old * target / rate))
    spectrum = np.fft.rfft(audio)
    new_spectrum = np.zeros(n_new // 2 + 1, dtype=spectrum.dtype)
    keep = min(spectrum.size, new_spectrum.size)
    new_spectrum[:keep] = spectrum[:keep]
    return (np.fft.irfft(new_spectrum, n=n_new) * (n_new / n_old)).astype(np.float32)


def prepare_audio(path, max_seconds=MAX_SECONDS, do_normalize=False,
                  sample_rate=SAMPLE_RATE, min_seconds=MIN_SECONDS):
    """Read a file. Return mono audio at 16 kHz, cut to the first max_seconds"""
    try:
        info = sf.info(str(path))
        frames = int(max_seconds * info.samplerate)
        audio, rate = sf.read(str(path), frames=frames, dtype="float32", always_2d=True)
    except RuntimeError as exc:
        raise AudioError(str(exc)) from exc
    audio = audio.mean(axis=1)
    if audio.size / rate < min_seconds:
        raise AudioError(f"the clip is shorter than {min_seconds} s")
    audio = resample(audio, rate, sample_rate)
    audio = audio[: int(max_seconds * sample_rate)]
    if do_normalize:
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    return audio.astype(np.float32)


class OnnxEmbedder:
    def __init__(self, onnx_path, meta_path, max_seconds=MAX_SECONDS):
        import onnxruntime as ort

        meta = json.loads(Path(meta_path).read_text())
        self.sample_rate = int(meta["sample_rate"])
        self.do_normalize = bool(meta.get("do_normalize", False))
        self.max_seconds = max_seconds

        options = ort.SessionOptions()
        # One thread and no memory pool keep the memory low on a small host
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(onnx_path), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        last = self.session.get_outputs()[0].shape[-1]
        self.dim = last if isinstance(last, int) else None

    def embed_file(self, path):
        audio = prepare_audio(
            path, self.max_seconds, self.do_normalize, self.sample_rate
        )
        out = self.session.run(None, {self.input_name: audio[None, :]})
        return out[0][0]