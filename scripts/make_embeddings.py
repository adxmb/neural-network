"""Make one embedding for each clip with a pretrained speech model. Save all of them in one file.

An embedding is a vector that the speech model makes from the sound. The script keeps the vector of
every layer of the model (the average over the time of the clip). Then you can test which layer is best.

    python scripts/make_embeddings.py --data dataset_globe_all --out experiments/emb_wavlm.npz

The folder layout is the same as for build_dataset: <data>/<accent>/<speaker>_<anything>.wav
The first run downloads the model (about 100 to 400 MB, depends on the model).
"""
import argparse
import json
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

from accent_recognition.data import AUDIO_EXTENSIONS, speaker_id
from accent_recognition.features import MAX_SECONDS, MIN_SECONDS, SAMPLE_RATE


def list_clips(root):
    """The same order and the same labels as build_dataset gives"""
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not classes:
        raise SystemExit(f"No accent folders found in {root}")
    clips = []
    for label, accent in enumerate(classes):
        for file in sorted((root / accent).iterdir()):
            if file.suffix.lower() in AUDIO_EXTENSIONS:
                clips.append((label, f"{accent}/{speaker_id(file)}", file))
    return classes, clips


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="microsoft/wavlm-base-plus",
                   help="a speech model on Hugging Face, for example facebook/wav2vec2-base")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = default)")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    classes, clips = list_clips(args.data)
    print(f"{len(clips)} clips, {len(classes)} accents: {classes}")

    extractor = AutoFeatureExtractor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).eval()

    embeddings, labels, groups, paths = [], [], [], []
    start = time.time()
    with torch.inference_mode():
        for i, (label, group, file) in enumerate(clips, 1):
            try:
                wave, _ = librosa.load(file, sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS)
                if wave.size < int(MIN_SECONDS * SAMPLE_RATE):
                    raise ValueError("audio too short")
                inputs = extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                hidden = model(**inputs, output_hidden_states=True).hidden_states
                # one vector for each layer: the average over the time of the clip
                vector = torch.stack(hidden)[:, 0].mean(dim=1)
            except Exception as exc:
                print(f"skipping {file}: {exc}")
                continue
            embeddings.append(vector.numpy().astype(np.float32))
            labels.append(label)
            groups.append(group)
            paths.append(str(file))
            if i % 100 == 0 or i == len(clips):
                rate = (time.time() - start) / i
                print(f"{i}/{len(clips)} clips, about {rate * (len(clips) - i) / 60:.0f} min left", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, embeddings=np.stack(embeddings), y=np.array(labels), groups=np.array(groups),
             paths=np.array(paths), classes=json.dumps(classes), model=args.model)
    print(f"saved {len(labels)} clips, {embeddings[0].shape[0]} layers, "
          f"{embeddings[0].shape[1]} values for each layer -> {args.out}")


if __name__ == "__main__":
    main()