#!/usr/bin/env python3
"""
align_dataset.py
----------------
Batch CTC Forced Alignment pipeline for full ASR datasets.
Takes a standard ASR manifest (JSON, JSONL, or CSV), performs frame-accurate
CTC forced alignment, segments long recordings into sub-30s training clips,
and partitions the exported clips into train, val, and test splits
grouped strictly by source recording to prevent acoustic data leakage.

Usage:
  python align_dataset.py \\
    --manifest raw_manifest.json \\
    --output-dir ./training_splits \\
    --lang ara \\
    --max-duration 25.0 \\
    --train-ratio 0.7 \\
    --val-ratio 0.1 \\
    --test-ratio 0.2
"""

import os
import sys
import json
import csv
import time
import random
import argparse
from typing import List, Dict, Any, Tuple, Optional

import torch
import soundfile as sf

# Import modular pipeline functions from align.py
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from align import (
    load_audio,
    load_alignment_model,
    extract_emissions,
    tokenize_transcript,
    build_trellis,
    backtrack_viterbi,
    merge_tokens_to_words,
    create_sub30s_splits,
    AudioSplit,
)


def load_manifest(manifest_path: str) -> List[Dict[str, str]]:
    """
    Loads an input manifest from JSON, JSON Lines (JSONL), or CSV.
    Returns a list of dicts with 'audio_filepath' and 'text'.
    """
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    records = []

    # 1. JSON or JSONL format
    if manifest_path.endswith(".json") or manifest_path.endswith(".jsonl"):
        with open(manifest_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content.startswith("["):
                # Standard JSON array
                raw_data = json.loads(content)
                for item in raw_data:
                    audio_fp = item.get("audio_filepath") or item.get("audio_path") or item.get("audio") or item.get("file")
                    text_str = item.get("text") or item.get("transcript") or item.get("sentence")
                    if audio_fp and text_str is not None:
                        records.append({"audio_filepath": str(audio_fp), "text": str(text_str)})
            else:
                # JSON Lines format
                for line in content.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    audio_fp = item.get("audio_filepath") or item.get("audio_path") or item.get("audio") or item.get("file")
                    text_str = item.get("text") or item.get("transcript") or item.get("sentence")
                    if audio_fp and text_str is not None:
                        records.append({"audio_filepath": str(audio_fp), "text": str(text_str)})

    # 2. CSV format
    elif manifest_path.endswith(".csv"):
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                audio_fp = row.get("audio_filepath") or row.get("audio_file") or row.get("audio") or row.get("file")
                text_str = row.get("text") or row.get("transcript") or row.get("sentence")
                if audio_fp and text_str is not None:
                    records.append({"audio_filepath": str(audio_fp), "text": str(text_str)})
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path} (expected .json, .jsonl, or .csv)")

    if not records:
        raise ValueError(f"No valid records found in manifest: {manifest_path}")

    return records


def partition_recordings(
    num_recordings: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42
) -> Dict[int, str]:
    """
    Partitions recording indices into train, val, and test groups.
    Grouping is done strictly by source recording to prevent acoustic data leakage.
    """
    total = train_ratio + val_ratio + test_ratio
    train_r = train_ratio / total
    val_r = val_ratio / total

    indices = list(range(num_recordings))
    random.Random(seed).shuffle(indices)

    n_train = int(num_recordings * train_r)
    n_val = int(num_recordings * val_r)

    recording_splits = {}
    for idx, rec_i in enumerate(indices):
        if idx < n_train:
            recording_splits[rec_i] = "train"
        elif idx < n_train + n_val:
            recording_splits[rec_i] = "val"
        else:
            recording_splits[rec_i] = "test"

    return recording_splits


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch CTC Forced Alignment pipeline for full ASR datasets."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to input dataset manifest (.json, .jsonl, or .csv) containing 'audio_filepath' and 'text'."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./dataset_splits",
        help="Root folder to save sliced wavs and partitioned manifests (train.json, val.json, test.json)."
    )
    parser.add_argument(
        "--lang",
        "--language",
        dest="lang",
        type=str,
        default=None,
        help="Language code according to ISO-639-3 (e.g. 'ara' for Arabic, 'eng' for English). "
             "Uses uroman to transliterate non-Latin text into MMS character tokens."
    )
    parser.add_argument(
        "--no_numbers_to_words",
        "--no-numbers-to-words",
        dest="numbers_to_words",
        action="store_false",
        help="Keep numbers as digits. By default numbers are written out as words before alignment "
             "(Darija rules for --lang ary), so they get aligned and appear as words in the clip text."
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=25.0,
        help="Target maximum duration (seconds) before splitting (default: 25.0s, guaranteed <30.0s)."
    )
    parser.add_argument(
        "--target-duration",
        type=float,
        default=12.0,
        help="Target duration (seconds) per clip split (default: 12.0s)."
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of recordings allocated to train split (default: 0.7)."
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of recordings allocated to validation split (default: 0.1)."
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of recordings allocated to test split (default: 0.2)."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device ('cuda' or 'cpu')."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for recording partition shuffling (default: 42)."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print(" BATCH CTC FORCED ALIGNMENT & DATASET PARTITIONING")
    print("=" * 70)

    # 1. Load Input Manifest
    records = load_manifest(args.manifest)
    total_recordings = len(records)
    print(f"[MANIFEST] Loaded {total_recordings} source recordings from: {args.manifest}")

    # 2. Partition source recordings strictly by recording ID
    recording_splits = partition_recordings(
        num_recordings=total_recordings,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )
    n_train_recs = sum(1 for s in recording_splits.values() if s == "train")
    n_val_recs = sum(1 for s in recording_splits.values() if s == "val")
    n_test_recs = sum(1 for s in recording_splits.values() if s == "test")
    print(f"[PARTITION] Grouped by source recording: {n_train_recs} train | {n_val_recs} val | {n_test_recs} test")

    # 3. Load Alignment Model & Derive Stride
    model, dictionary = load_alignment_model(device=args.device)
    blank_id = dictionary["<blank>"]

    # Prepare Output Directories
    wavs_dir = os.path.join(args.output_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    manifest_by_split: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": []
    }
    all_manifest_records: List[Dict[str, Any]] = []
    metadata_rows: List[List[str]] = []

    total_raw_sec = 0.0
    total_seg_sec = 0.0
    succeeded_recordings = 0
    skipped_recordings = 0
    start_time_all = time.time()

    print("\n" + "-" * 70)
    print(f" Starting batch alignment of {total_recordings} recordings...")
    print("-" * 70)

    for rec_i, rec in enumerate(records):
        audio_path = rec["audio_filepath"]
        text_str = rec["text"]
        split_name = recording_splits[rec_i]
        rec_stem = f"rec_{rec_i:04d}"

        # Resolve relative audio path if needed
        if not os.path.isabs(audio_path):
            manifest_dir = os.path.dirname(os.path.abspath(args.manifest))
            candidate = os.path.join(manifest_dir, audio_path)
            if os.path.exists(candidate):
                audio_path = candidate

        if not os.path.exists(audio_path):
            print(f"  [{rec_i+1:04d}/{total_recordings}] [SKIP] Audio file not found: {audio_path}")
            skipped_recordings += 1
            continue

        if not text_str.strip():
            print(f"  [{rec_i+1:04d}/{total_recordings}] [SKIP] Empty transcript: {audio_path}")
            skipped_recordings += 1
            continue

        try:
            # Load and resample audio
            waveform, sr = load_audio(audio_path, target_sr=16000)
            raw_duration = waveform.shape[1] / sr
            total_raw_sec += raw_duration

            # Tokenize transcript
            raw_words, clean_words, word_tokens, tokens, original_tokens, source_index = tokenize_transcript(
                text_str, dictionary, language=args.lang,
                numbers_to_words=args.numbers_to_words, return_original=True
            )

            if len(tokens) == 0:
                print(f"  [{rec_i+1:04d}/{total_recordings}] [SKIP] No valid tokens in transcript for {audio_path}")
                skipped_recordings += 1
                continue

            # Extract acoustic frame emissions
            emissions = extract_emissions(model, waveform, device=args.device)

            # Mathematical validation: CTC requires time frames >= token sequence length
            if emissions.shape[0] < len(tokens):
                print(f"  [{rec_i+1:04d}/{total_recordings}] [SKIP] Audio frames ({emissions.shape[0]}) < tokens ({len(tokens)}) for {audio_path}")
                skipped_recordings += 1
                continue

            # Build Trellis & Backtrack Viterbi
            trellis = build_trellis(emissions, tokens, blank_id=blank_id)
            path = backtrack_viterbi(trellis, emissions, tokens, blank_id=blank_id)

            # Merge tokens to word spans
            word_segments = merge_tokens_to_words(
                path=path,
                word_tokens=word_tokens,
                raw_words=raw_words,
                clean_words=clean_words,
                sample_rate=sr,
                frame_stride=320,
                source_index=source_index
            )

            # Group into balanced sub-30s splits
            splits = create_sub30s_splits(
                word_segments=word_segments,
                total_audio_duration=raw_duration,
                max_duration=args.max_duration,
                target_duration=args.target_duration,
                original_tokens=original_tokens
            )

            # Slice and save audio clips
            rec_seg_sec = 0.0
            for split in splits:
                start_samp = int(split.start_time * sr)
                end_samp = int(split.end_time * sr)
                clip = waveform[:, start_samp:end_samp]

                clip_filename = f"{rec_stem}_split_{split.split_id:04d}.wav"
                clip_path = os.path.join(wavs_dir, clip_filename)
                sf.write(clip_path, clip.cpu().t().numpy(), sr)

                record = {
                    "split_id": f"{rec_stem}_{split.split_id:04d}",
                    "source_recording": os.path.abspath(audio_path),
                    "split": split_name,
                    "audio_filepath": os.path.abspath(clip_path),
                    "text": split.text,
                    "text_original": split.text_original,
                    "duration": round(split.duration, 3),
                    "start_time": split.start_time,
                    "end_time": split.end_time
                }

                manifest_by_split[split_name].append(record)
                all_manifest_records.append(record)
                metadata_rows.append([clip_filename, split.text, f"{split.duration:.2f}", split_name])
                rec_seg_sec += split.duration

            total_seg_sec += rec_seg_sec
            succeeded_recordings += 1

            print(f"  [{rec_i+1:04d}/{total_recordings}] [OK] {rec_stem} ({split_name}) | {raw_duration:.1f}s -> {len(splits)} clips ({rec_seg_sec:.1f}s)")

        except Exception as e:
            print(f"  [{rec_i+1:04d}/{total_recordings}] [ERROR] Failed processing {audio_path}: {e}")
            skipped_recordings += 1

    # 4. Write Partition Manifests: train.json, val.json, test.json
    for split_key, split_records in manifest_by_split.items():
        out_split_file = os.path.join(args.output_dir, f"{split_key}.json")
        with open(out_split_file, "w", encoding="utf-8") as f:
            json.dump(split_records, f, indent=2, ensure_ascii=False)
        print(f"[EXPORT] {split_key.upper()} manifest ({len(split_records)} clips) -> {out_split_file}")

    # Full combined manifest.json and metadata.csv
    full_manifest_file = os.path.join(args.output_dir, "manifest.json")
    with open(full_manifest_file, "w", encoding="utf-8") as f:
        json.dump(all_manifest_records, f, indent=2, ensure_ascii=False)

    metadata_csv_file = os.path.join(args.output_dir, "metadata.csv")
    with open(metadata_csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_file", "transcript", "duration_sec", "split"])
        writer.writerows(metadata_rows)

    elapsed_min = (time.time() - start_time_all) / 60.0

    print("\n" + "=" * 70)
    print(" BATCH DATASET ALIGNMENT COMPLETE")
    print("=" * 70)
    print(f"  Source Recordings:   {total_recordings} total ({succeeded_recordings} succeeded, {skipped_recordings} skipped)")
    print(f"  Total Raw Audio:     {total_raw_sec/3600:.2f} hours ({total_raw_sec:.1f} seconds)")
    print(f"  Total Segmented:     {total_seg_sec/3600:.2f} hours ({total_seg_sec:.1f} seconds)")
    print(f"  Total Clips:         {len(all_manifest_records)} clips")
    print(f"  Partition Splits:    Train: {len(manifest_by_split['train'])} | Val: {len(manifest_by_split['val'])} | Test: {len(manifest_by_split['test'])}")
    print(f"  Elapsed Time:        {elapsed_min:.2f} minutes")
    print(f"  Output Directory:    {os.path.abspath(args.output_dir)}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
