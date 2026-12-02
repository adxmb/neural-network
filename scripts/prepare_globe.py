"""Build a dataset folder from the GLOBE corpus on Hugging Face (CC0 licence for the first version).

It writes the same layout as prepare_dataset.py: <out>/<accent>/<speaker>_<number>.wav (mono, 16 kHz).
The speaker is the part of the file name before the first "_".

The script reads the data as a stream. It makes two passes:
  1. It reads the accent and speaker columns. It picks the speakers.
  2. It reads the audio and keeps the clips of the chosen speakers. It stops when it has them all.
Use --split test. It is small (about 0.5 GB). The train split is 47.6 GB. Do not use it for a quick test.

    # See the accent names and the speakers for each accent
    python scripts/prepare_globe.py --split test --list

    # Build the dataset. The part after "=" is the name of the folder
    python scripts/prepare_globe.py --split test \\
        --accents "Australian English=australian" "New Zealand English=new-zealand" --min-clips 3

Corpus: https://huggingface.co/datasets/MushanW/GLOBE
"""
import argparse
import csv
import io
import random
import re
from collections import defaultdict
from pathlib import Path

import librosa
import soundfile as sf
from datasets import Audio, load_dataset

from accent_recognition.features import SAMPLE_RATE

DATASET = "MushanW/GLOBE"


def safe_name(text):
    """Lower-case letters and digits, joined by "-". There is no "_", because the speaker is the
    part of the file name before the first "_"."""
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def scan_metadata(split):
    """Count the clips of each (accent, speaker)"""
    ds = load_dataset(DATASET, split=split, streaming=True, columns=["speaker_id", "accent"])
    clips = defaultdict(int)
    for i, row in enumerate(ds, 1):
        clips[(row["accent"], str(row["speaker_id"]))] += 1
        if i % 2000 == 0:
            print(f"\r{i} rows read", end="", flush=True)
    print()
    return clips


def decode(data):
    """Make a mono 16 kHz signal from the bytes of an audio file"""
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32")
    except Exception:
        return librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)[0]
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    return y


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="print the speakers for each accent and exit")
    p.add_argument("--accents", nargs="+", metavar="NAME=FOLDER")
    p.add_argument("--split", default="test", help="split of the corpus (default: test)")
    p.add_argument("--speakers-per-accent", type=int, default=65)
    p.add_argument("--clips-per-speaker", type=int, default=8)
    p.add_argument("--min-clips", type=int, default=3, help="ignore speakers with fewer clips")
    p.add_argument("--min-seconds", type=float, default=1.0, help="skip clips shorter than this")
    p.add_argument("--out", type=Path, default=Path("dataset_globe"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="write into a folder that is not empty")
    args = p.parse_args()

    print("pass 1: reading the accent and speaker columns ...")
    clips = scan_metadata(args.split)
    speakers = defaultdict(list)
    for (accent, spk), n in clips.items():
        speakers[accent].append((spk, n))

    print(f"{'accent':<55}{'speakers':>9}{'clips':>9}")
    for accent, items in sorted(speakers.items(), key=lambda kv: -len(kv[1])):
        print(f"{accent:<55}{len(items):>9}{sum(n for _, n in items):>9}")
    if args.list:
        return
    if not args.accents:
        raise SystemExit("use --accents NAME=FOLDER ... (see the table above)")

    folders = {}
    for item in args.accents:
        name, _, folder = item.partition("=")
        if name not in speakers:
            raise SystemExit(f"unknown accent: {name!r}. Use the exact name from the table.")
        folders[name] = safe_name(folder or name)
    if len(set(folders.values())) != len(folders):
        raise SystemExit("two accents have the same folder name")
    if args.out.exists() and any(args.out.iterdir()) and not args.force:
        raise SystemExit(f"{args.out} is not empty. Use another folder name. "
                         f"(--force would mix old and new files.)")

    rng = random.Random(args.seed)
    plan = {}  # (accent, speaker) -> number of clips to read
    for accent in folders:
        ok = sorted(s for s, n in speakers[accent] if n >= args.min_clips)
        if len(ok) < args.speakers_per_accent:
            print(f"warning: {accent} has only {len(ok)} speakers with at least {args.min_clips} clips")
        for spk in sorted(rng.sample(ok, min(len(ok), args.speakers_per_accent))):
            plan[(accent, spk)] = min(args.clips_per_speaker, clips[(accent, spk)])

    print(f"pass 2: reading the audio of {len(plan)} speakers.")
    ds = load_dataset(DATASET, split=args.split, streaming=True).cast_column(
        "audio", Audio(decode=False))

    args.out.mkdir(parents=True, exist_ok=True)
    seen = defaultdict(int)
    kept = defaultdict(int)
    remaining = sum(plan.values())
    with open(args.out / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "speaker", "accent"])
        for row in ds:
            key = (row["accent"], str(row["speaker_id"]))
            if key not in plan or seen[key] >= plan[key]:
                continue
            seen[key] += 1
            remaining -= 1
            try:
                y = decode(row["audio"]["bytes"])
            except Exception as exc:
                print(f"skipping a clip of {key[1]}: {exc}")
                y = None
            if y is not None and len(y) >= args.min_seconds * SAMPLE_RATE:
                folder = folders[key[0]]
                spk = safe_name(key[1])
                dest = args.out / folder / f"{spk}_{seen[key]}.wav"
                dest.parent.mkdir(parents=True, exist_ok=True)
                sf.write(dest, y, SAMPLE_RATE, subtype="PCM_16")
                writer.writerow([str(dest.relative_to(args.out)), spk, folder])
                f.flush()
                kept[key[0]] += 1
            if remaining == 0:
                break

    for accent, folder in folders.items():
        n_spk = sum(1 for a, _ in plan if a == accent)
        print(f"{folder}: {n_spk} speakers, {kept[accent]} clips")
    print(f"\nwrote {sum(kept.values())} clips to {args.out}/")


if __name__ == "__main__":
    main()