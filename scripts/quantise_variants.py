"""Make int8 variants of the WavLM ONNX file and compare each with fp32.

Run:
    python scripts/quantise_variants.py --onnx-dir experiments/onnx \
        --data dataset_globe_all
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from onnxruntime.quantization import QuantType, quantize_dynamic

SAMPLE_RATE = 16000


def load_clip(path, do_normalize):
    audio, rate = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        raise SystemExit(f"{path}: sample rate {rate}, expected {SAMPLE_RATE}")
    if do_normalize:
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    return audio.astype(np.float32)[None, :]


def make_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )


def embed(session, clips):
    name = session.get_inputs()[0].name
    return np.stack([session.run(None, {name: c})[0][0] for c in clips])


def cosine(a, b):
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / den


def node_names(onnx_path):
    import onnx

    model = onnx.load(str(onnx_path))
    return [n.name for n in model.graph.node]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", default="experiments/onnx")
    parser.add_argument("--data", default="dataset_globe_all")
    parser.add_argument("--clips", type=int, default=24)
    args = parser.parse_args()

    folder = Path(args.onnx_dir)
    fp32 = folder / "wavlm_fp32.onnx"
    meta = json.loads((folder / "meta.json").read_text())

    wavs = sorted(Path(args.data).glob("*/*.wav"))
    random.Random(0).shuffle(wavs)
    wavs = wavs[: args.clips]
    clips = [load_clip(p, meta.get("do_normalize", False)) for p in wavs]

    reference = embed(make_session(fp32), clips)

    names = node_names(fp32)
    early = [n for n in names if "layers.0/" in n or "layers.1/" in n]
    print(f"graph has {len(names)} nodes; {len(early)} are in layers 0 and 1")

    ops = ["MatMul", "Gemm"]
    variants = {
        "q_matmul": dict(op_types_to_quantize=ops, per_channel=False),
        "q_matmul_pc": dict(op_types_to_quantize=ops, per_channel=True),
        "q_matmul_pc_skip01": dict(
            op_types_to_quantize=ops,
            per_channel=True,
            nodes_to_exclude=early,
        ),
    }

    for label, kwargs in variants.items():
        out = folder / f"wavlm_{label}.onnx"
        quantize_dynamic(
            str(fp32),
            str(out),
            weight_type=QuantType.QInt8,
            **kwargs,
        )
        vectors = embed(make_session(out), clips)
        sims = cosine(reference, vectors)
        size_mb = out.stat().st_size / 1e6
        print(
            f"{label}: {size_mb:.0f} MB, cosine lowest {sims.min():.5f}, "
            f"mean {sims.mean():.5f}"
        )


if __name__ == "__main__":
    main()