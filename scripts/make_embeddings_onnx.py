"""Make one embedding per clip with the ONNX file (the same code path as the app).

Run:
    python scripts/make_embeddings_onnx.py --data dataset_globe_all \
        --onnx experiments/onnx/wavlm_q_matmul_pc.onnx \
        --meta experiments/onnx/meta.json --out experiments/emb_onnx.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf


def list_clips(root):
    root = Path(root)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    paths, labels, groups = [], [], []
    for index, name in enumerate(classes):
        for wav in sorted((root / name).glob("*.wav")):
            speaker = wav.stem.split("_")[0]
            paths.append(str(wav))
            labels.append(index)
            groups.append(f"{name}/{speaker}")
    return paths, np.array(labels), np.array(groups), classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        args.onnx, options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    paths, y, groups, classes = list_clips(args.data)
    vectors = []
    for i, path in enumerate(paths):
        audio, rate = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != meta["sample_rate"]:
            raise SystemExit(f"{path}: sample rate {rate}")
        if meta.get("do_normalize"):
            audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        out = session.run(None, {input_name: audio.astype(np.float32)[None, :]})
        vectors.append(out[0][0])
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(paths)} clips", flush=True)

    embeddings = np.stack(vectors)[:, None, :]
    np.savez(
        args.out,
        embeddings=embeddings,
        y=y,
        groups=groups,
        paths=np.array(paths),
        classes=json.dumps(classes),
        model=f"{meta['model']} layer {meta['layer']} (onnx int8)",
    )
    print("saved", embeddings.shape, "to", args.out)


if __name__ == "__main__":
    main()