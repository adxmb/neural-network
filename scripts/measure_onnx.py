"""Measure the memory and the time of the ONNX model. It does not import torch, transformers or librosa.
Run it in a fresh process.

    python scripts/measure_onnx.py --onnx experiments/onnx/wavlm_int8.onnx --clip <file>.wav
    docker run --memory 512m ...
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: kilobytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", required=True)
    p.add_argument("--clip", required=True)
    args = p.parse_args()

    meta = json.loads((Path(args.onnx).parent / "meta.json").read_text())
    wave, rate = sf.read(args.clip, dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    assert rate == meta["sample_rate"], f"the clip must be {meta['sample_rate']} Hz"
    if meta["do_normalize"]:
        wave = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
    x = wave[None, :].astype(np.float32)
    print(f"clip: {wave.size / rate:.1f} s. Memory after the imports: {peak_mb():.0f} MB")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # a small host has few CPU cores
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
    print(f"model loaded. Peak memory: {peak_mb():.0f} MB")

    session.run(None, {"input_values": x})  # the first run is slower
    start = time.time()
    vector = session.run(None, {"input_values": x})[0][0]
    print(f"one clip: {time.time() - start:.2f} s. Peak memory: {peak_mb():.0f} MB. Vector size: {vector.shape[0]}")


if __name__ == "__main__":
    main()