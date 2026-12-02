"""Export the speech model to ONNX. The model stops after one layer, and the average over time is inside the file.
The file gives one vector for a clip. The script also makes an int8 copy and compares the vectors.

    python scripts/export_onnx.py --data dataset_globe_all --out experiments/onnx
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

from accent_recognition.data import AUDIO_EXTENSIONS
from accent_recognition.features import MAX_SECONDS, SAMPLE_RATE


class Embedder(torch.nn.Module):
    """samples in, one vector out: the average over time of one layer"""

    def __init__(self, model, layer):
        super().__init__()
        self.model = model
        self.layer = layer

    def forward(self, input_values):
        hidden = self.model(input_values, output_hidden_states=True).hidden_states
        return hidden[self.layer].mean(dim=1)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="a dataset folder, to take some clips for the comparison")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="microsoft/wavlm-base-plus")
    p.add_argument("--layer", type=int, default=8)
    p.add_argument("--clips", type=int, default=12)
    args = p.parse_args()

    from onnxruntime import InferenceSession
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out / "wavlm_fp32.onnx", out / "wavlm_int8.onnx"

    extractor = AutoFeatureExtractor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).eval()
    model.encoder.layers = model.encoder.layers[:args.layer]
    embedder = Embedder(model, args.layer).eval()

    dummy = torch.randn(1, 4 * SAMPLE_RATE)
    kwargs = dict(input_names=["input_values"], output_names=["embedding"],
                  dynamic_axes={"input_values": {1: "samples"}}, opset_version=17)
    with torch.inference_mode():
        try:
            torch.onnx.export(embedder, (dummy,), str(fp32), dynamo=False, **kwargs)
        except TypeError:  # an older torch has no dynamo argument
            torch.onnx.export(embedder, (dummy,), str(fp32), **kwargs)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    (out / "meta.json").write_text(json.dumps({
        "model": args.model, "layer": args.layer,
        "do_normalize": bool(getattr(extractor, "do_normalize", False)),
        "sample_rate": SAMPLE_RATE}, indent=2))
    print(f"fp32 file: {fp32.stat().st_size / 1e6:.0f} MB. int8 file: {int8.stat().st_size / 1e6:.0f} MB")

    files = sorted(f for f in Path(args.data).rglob("*") if f.suffix.lower() in AUDIO_EXTENSIONS)
    step = max(1, len(files) // args.clips)
    sessions = {name: InferenceSession(str(path), providers=["CPUExecutionProvider"])
                for name, path in (("onnx fp32", fp32), ("onnx int8", int8))}
    rows = {name: [] for name in sessions}
    with torch.inference_mode():
        for file in files[::step][:args.clips]:
            wave, _ = librosa.load(file, sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS)
            x = extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_values"].astype(np.float32)
            reference = embedder(torch.from_numpy(x)).numpy()[0]
            for name, session in sessions.items():
                vector = session.run(None, {"input_values": x})[0][0]
                rows[name].append((cosine(vector, reference), float(np.abs(vector - reference).max())))
    for name, values in rows.items():
        cos, diff = zip(*values)
        print(f"{name}: cosine with PyTorch, lowest {min(cos):.5f}, mean {np.mean(cos):.5f}; "
              f"largest difference {max(diff):.4f}")


if __name__ == "__main__":
    main()