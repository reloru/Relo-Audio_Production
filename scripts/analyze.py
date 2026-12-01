#!/usr/bin/env python3
"""Analyze an audio file: loudness, peak, tempo, key, and Essentia classifier tags.

Usage: python3 scripts/analyze.py <audio file> [--out output/] [--top 5] [--no-models]

Writes <out>/<file stem>/analysis.json and spectrogram.png, and prints the JSON.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import librosa
import numpy as np
import pyloudnorm
from scipy.signal import resample_poly

MODELS_DIR = Path(os.environ.get("ESSENTIA_MODELS", "/opt/essentia-models"))
EMBEDDING_MODEL = "discogs-effnet-bs64-1.pb"
EMBEDDING_OUTPUT = "PartitionedCall:1"
HEADS = ["genre_discogs400", "mtg_jamendo_moodtheme", "mtg_jamendo_instrument", "danceability", "voice_instrumental"]


def loudness(path):
    y, sr = librosa.load(path, sr=None, mono=False)
    y = np.atleast_2d(y).T  # samples x channels, as pyloudnorm expects
    lufs = pyloudnorm.Meter(sr).integrated_loudness(y) if len(y) >= sr * 0.4 else None
    sample_peak = float(np.max(np.abs(y)))
    true_peak = float(np.max(np.abs(resample_poly(y, 4, 1, axis=0))))
    db = lambda v: round(20 * np.log10(v), 2) if v > 0 else None
    return {
        "sample_rate": int(sr),
        "channels": int(y.shape[1]),
        "duration_s": round(len(y) / sr, 2),
        "integrated_lufs": round(lufs, 2) if lufs is not None and np.isfinite(lufs) else None,
        "sample_peak_dbfs": db(sample_peak),
        "true_peak_dbtp": db(true_peak),
    }


def tempo_and_key(path):
    import essentia.standard as es

    audio = es.MonoLoader(filename=str(path), sampleRate=44100)()
    bpm, _, confidence, _, _ = es.RhythmExtractor2013(method="multifeature")(audio)
    key, scale, strength = es.KeyExtractor(profileType="edma")(audio)
    return {
        "bpm": round(float(bpm), 1),
        "bpm_confidence": round(float(confidence), 2),
        "key": f"{key} {scale}",
        "key_strength": round(float(strength), 2),
    }


def classify(path, top):
    import essentia.standard as es

    audio = es.MonoLoader(filename=str(path), sampleRate=16000, resampleQuality=4)()
    embeddings = es.TensorflowPredictEffnetDiscogs(
        graphFilename=str(MODELS_DIR / EMBEDDING_MODEL), output=EMBEDDING_OUTPUT
    )(audio)
    results = {}
    for head in HEADS:
        meta = json.loads((MODELS_DIR / f"{head}-discogs-effnet-1.json").read_text())
        node_in = meta["schema"]["inputs"][0]["name"]
        node_out = next(o["name"] for o in meta["schema"]["outputs"] if o.get("output_purpose") == "predictions")
        preds = es.TensorflowPredict2D(
            graphFilename=str(MODELS_DIR / f"{head}-discogs-effnet-1.pb"), input=node_in, output=node_out
        )(embeddings).mean(axis=0)
        order = np.argsort(preds)[::-1][:top]
        results[head] = {meta["classes"][i]: round(float(preds[i]), 3) for i in order}
    return results


def spectrogram(path, png):
    import matplotlib

    matplotlib.use("Agg")
    import librosa.display
    import matplotlib.pyplot as plt

    y, sr = librosa.load(path, sr=22050, mono=True)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    img = librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="log", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+.0f dB")
    ax.set_title(Path(path).name)
    fig.tight_layout()
    fig.savefig(png)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("file", type=Path)
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--top", type=int, default=5, help="labels to keep per classifier")
    p.add_argument("--no-models", action="store_true", help="skip the Essentia classifiers")
    args = p.parse_args()
    if not args.file.is_file():
        sys.exit(f"not a file: {args.file}")

    out_dir = args.out / args.file.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"file": str(args.file), **loudness(args.file), **tempo_and_key(args.file)}
    if not args.no_models:
        report["tags"] = classify(args.file, args.top)
    spectrogram(args.file, out_dir / "spectrogram.png")

    (out_dir / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {out_dir}/analysis.json and spectrogram.png", file=sys.stderr)


if __name__ == "__main__":
    main()
