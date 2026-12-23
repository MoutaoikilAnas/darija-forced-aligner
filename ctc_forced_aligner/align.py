#!/usr/bin/env python3
"""
align.py
--------
CTC Forced Aligner for segmenting audio into sub-30s ASR training clips.
Takes an audio file and a transcript (text string or file path), performs
frame-level forced alignment using Meta's MMS model, and outputs a folder
containing:
  - split_XXXX.wav    (audio clip, under 30 seconds)
  - split_XXXX.txt    (matching transcript for this clip)
  - manifest.json     (complete dataset manifest)
  - metadata.csv      (standard format for ASR training)
"""

import os
import sys
import json
import csv
import argparse
import unicodedata
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import re

import torch
import torchaudio
from torchaudio.models import wav2vec2_model

from numbers_to_words import convert_word as convert_number_word


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------
@dataclass
class Point:
    token_index: int  # 0 = before the first letter, j = the j-th letter of the transcript
    time_index: int  # emission frame index (one frame = 20 ms)
    score: float


@dataclass
class WordSegment:
    word: str
    clean_word: str
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    score: float
    source_index: int = -1  # index of the original transcript token this word comes from


@dataclass
class AudioSplit:
    split_id: int
    text: str
    start_time: float
    end_time: float
    duration: float
    words: List[str]
    wav_filename: str
    txt_filename: str
    text_original: str = ""  # the same stretch of the transcript before numbers were written out
    word_indices: List[int] = field(default_factory=list)  # indices of this clip's words in the word segments


# ---------------------------------------------------------------------------
# Step 1: Load Audio
# ---------------------------------------------------------------------------
def load_audio(audio_path: str, target_sr: int = 16000) -> Tuple[torch.Tensor, int]:
    """
    Loads an audio file, converts it to mono, and resamples to target_sr (16 kHz).
    Uses soundfile as a primary backend to bypass TorchCodec dependencies.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        import soundfile as sf
        data, sr = sf.read(audio_path)
        tensor = torch.from_numpy(data).float()
        if tensor.ndim == 1:
            waveform = tensor.unsqueeze(0)
        else:
            waveform = tensor.t()
    except Exception:
        waveform, sr = torchaudio.load(audio_path)

    # Convert stereo/multichannel to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample to 16 kHz if necessary
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=target_sr)
        sr = target_sr

    duration = waveform.shape[1] / sr
    print(f"[1] Loaded Audio: {audio_path}")
    print(f"    - Sample Rate: {sr} Hz | Duration: {duration:.2f}s ({duration/60:.2f} mins) | Shape: {tuple(waveform.shape)}")
    return waveform, sr


# ---------------------------------------------------------------------------
# Step 2: Load Alignment Model
# ---------------------------------------------------------------------------
MODEL_URL = "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt"
DICT_URL = "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/dictionary.txt"
CACHE_DIR = os.path.expanduser("~/.cache/ctc_alignment_mling_uroman")


def load_alignment_model(device: str = "cpu"):
    """
    Loads Meta's MMS forced-alignment checkpoint (ctc_alignment_mling_uroman)
    the same way fairseq's examples/mms/data_prep/align_utils.py load_model_dict()
    does: download the raw state_dict and dictionary, rebuild the wav2vec 2.0
    network, and load the weights into it.
    """
    print(f"[2] Loading MMS Alignment Model onto device: '{device}'...")
    os.makedirs(CACHE_DIR, exist_ok=True)

    model_path_name = os.path.join(CACHE_DIR, "model.pt")
    if not os.path.exists(model_path_name):
        torch.hub.download_url_to_file(MODEL_URL, model_path_name)
    state_dict = torch.load(model_path_name, map_location="cpu")

    model = wav2vec2_model(
        extractor_mode="layer_norm",
        extractor_conv_layer_config=[
            (512, 10, 5),
            (512, 3, 2),
            (512, 3, 2),
            (512, 3, 2),
            (512, 3, 2),
            (512, 2, 2),
            (512, 2, 2),
        ],
        extractor_conv_bias=True,
        encoder_embed_dim=1024,
        encoder_projection_dropout=0.0,
        encoder_pos_conv_kernel=128,
        encoder_pos_conv_groups=16,
        encoder_num_layers=24,
        encoder_num_heads=16,
        encoder_attention_dropout=0.0,
        encoder_ff_interm_features=4096,
        encoder_ff_interm_dropout=0.1,
        encoder_dropout=0.0,
        encoder_layer_norm_first=True,
        encoder_layer_drop=0.1,
        aux_num_out=31,
    )
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    dict_path_name = os.path.join(CACHE_DIR, "dictionary.txt")
    if not os.path.exists(dict_path_name):
        torch.hub.download_url_to_file(DICT_URL, dict_path_name)
    with open(dict_path_name) as f:
        dictionary = {l.strip(): i for i, l in enumerate(f.readlines())}

    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"    - Architecture: Wav2Vec 2.0 ({num_params:.1f}M parameters)")
    print(f"    - Vocabulary Size: {len(dictionary)} tokens (blank = '<blank>' at index {dictionary['<blank>']})")
    return model, dictionary


# ---------------------------------------------------------------------------
# Step 3: Extract Frame Emissions (Chunked to prevent GPU OOM on long audio)
# ---------------------------------------------------------------------------
def extract_emissions(
    model,
    waveform: torch.Tensor,
    device: str = "cpu",
    chunk_sec: float = 30.0,
    context_sec: float = 3.0,
    sr: int = 16000
) -> torch.Tensor:
    """
    Runs inference in sliding windows with two-sided symmetric context padding
    to prevent GPU Out-of-Memory (OOM) errors on long audio files, matching
    Fairseq's robust boundary context windowing.
    """
    total_samples = waveform.shape[1]
    total_sec = total_samples / sr

    # For short audio (<= 25s), single forward pass
    if total_sec <= 25.0:
        with torch.inference_mode():
            outputs = model(waveform.to(device))
            emissions = outputs[0] if isinstance(outputs, tuple) else outputs
            emissions = torch.log_softmax(emissions, dim=-1).squeeze(0).cpu()
        print(f"[3] Extracted Acoustic Emissions (Single Pass):")
        print(f"    - Output Matrix Shape: {tuple(emissions.shape)} ({emissions.shape[0]} frames x {emissions.shape[1]} classes)")
        return emissions

    # For long audio (> 25s), chunked extraction with symmetric context padding
    print(f"[3] Extracting Acoustic Emissions via Sliding Windows ({chunk_sec}s chunks with ±{context_sec}s context padding)...")
    stride = 320
    all_emissions = []
    curr_sec = 0.0

    with torch.inference_mode():
        while curr_sec < total_sec:
            t_start = curr_sec
            t_end = min(curr_sec + chunk_sec, total_sec)

            pad_left_sec = max(t_start - context_sec, 0.0)
            pad_right_sec = min(t_end + context_sec, total_sec)

            s_start = int(pad_left_sec * sr)
            s_end = int(pad_right_sec * sr)

            chunk = waveform[:, s_start:s_end].to(device)
            out = model(chunk)
            em = out[0] if isinstance(out, tuple) else out
            em = torch.log_softmax(em, dim=-1).squeeze(0).cpu()

            start_idx = int(t_start * sr / stride) - int(pad_left_sec * sr / stride)
            end_idx = min(int(t_end * sr / stride) - int(pad_left_sec * sr / stride), em.shape[0])

            cropped = em[start_idx:end_idx]
            all_emissions.append(cropped)
            curr_sec += chunk_sec

    emissions = torch.cat(all_emissions, dim=0)
    print(f"    - Concatenated Emission Matrix Shape: {tuple(emissions.shape)} ({emissions.shape[0]} frames x {emissions.shape[1]} classes)")
    return emissions


# ---------------------------------------------------------------------------
# Step 4: Clean & Tokenize Transcript
# ---------------------------------------------------------------------------
def tokenize_transcript(
    transcript_input: str,
    dictionary: Dict[str, int],
    language: Optional[str] = None,
    numbers_to_words: bool = True,
    return_original: bool = False,
):
    """
    Loads transcript from file or raw string.
    If numbers_to_words is True, numbers are first written out as words
    (Darija rules for 'ary', see numbers_to_words.py), so they can be aligned.
    If language is specified (e.g. 'ara' for Arabic, 'ary' for Moroccan Darija)
    and non-English, uses uroman to transliterate native text into MMS character tokens.

    Returns (raw_words, clean_words, word_tokens, tokens).
    With return_original=True it also returns (original_tokens, source_index):
    the transcript split on spaces before any change, and for each kept word the
    index of the original token it comes from.
    """
    # If transcript_input is a path to a readable file, load its content
    if os.path.isfile(transcript_input):
        print(f"[4] Reading transcript from file: {transcript_input}")
        with open(transcript_input, "r", encoding="utf-8") as f:
            raw_text = f.read().strip()
    else:
        raw_text = transcript_input.strip()

    # Pre-clean formatting characters (e.g. Wikipedia pipes, tabs) into spaces
    raw_text_clean = re.sub(r"[\|\_\t\r\n]+", " ", raw_text)
    original_tokens = raw_text_clean.split()

    # Write numbers out as words ("1792" -> "ألف و سبعمية و تنين و تسعين"), keeping
    # for each new word the index of the original token it comes from.
    expanded = []  # (word, index in original_tokens)
    for orig_i, tok in enumerate(original_tokens):
        new_words = convert_number_word(tok, language) if numbers_to_words else [tok]
        expanded.extend((w, orig_i) for w in new_words)

    raw_words = [w.strip(".,!?;:\"'()[]{}«»ـ") for w, _ in expanded]
    raw_sources = [orig_i for _, orig_i in expanded]

    uroman_instance = None
    use_uroman = False
    if language is not None and language.lower() not in ["eng", "en", "english"]:
        use_uroman = True
        try:
            import uroman as ur
            uroman_instance = ur.Uroman()
            print(f"[4] Enabled uroman romanization for language: '{language}'")
        except ImportError:
            raise ImportError(
                "uroman is required for non-English alignment. "
                "Install it using: python3 -m pip install uroman"
            )

    aligned_raw_words = []
    clean_words = []
    word_tokens = []
    source_index = []

    for raw_w, orig_i in zip(raw_words, raw_sources):
        if use_uroman and uroman_instance is not None:
            rom_w = uroman_instance.romanize_string(raw_w, lcode=language).lower()
        else:
            rom_w = raw_w.lower()

        # Normalize accents / NFKD
        norm_w = unicodedata.normalize('NFKD', rom_w).encode('ascii', 'ignore').decode('utf-8').lower()
        # Keep only characters in MMS dictionary
        char_filtered = ''.join(c for c in norm_w if c in dictionary)
        if char_filtered:
            aligned_raw_words.append(raw_w)
            source_index.append(orig_i)
            clean_words.append(char_filtered)
            word_tokens.append([dictionary[c] for c in char_filtered])

    flattened_tokens = [tok for w_tok in word_tokens for tok in w_tok]

    print(f"[4] Tokenized Transcript:")
    print(f"    - Original Word Count: {len(original_tokens)} words")
    if numbers_to_words and len(raw_words) != len(original_tokens):
        print(f"    - Numbers as Words:    {len(raw_words)} words after writing numbers out")
    print(f"    - Aligned Word Count:  {len(aligned_raw_words)} words")
    print(f"    - Character Tokens:    {len(flattened_tokens)} tokens")
    if use_uroman and aligned_raw_words:
        sample_preview = " | ".join(f"{aligned_raw_words[i]} -> {clean_words[i]}" for i in range(min(5, len(aligned_raw_words))))
        print(f"    - Romanized Sample:    {sample_preview}")

    if return_original:
        return aligned_raw_words, clean_words, word_tokens, flattened_tokens, original_tokens, source_index
    return aligned_raw_words, clean_words, word_tokens, flattened_tokens


# ---------------------------------------------------------------------------
# Step 5: Build CTC Trellis Dynamic Programming Matrix
# ---------------------------------------------------------------------------
def build_trellis(emissions: torch.Tensor, tokens: List[int], blank_id: int = 0) -> torch.Tensor:
    """
    Constructs the 2D Dynamic Programming CTC Trellis grid.
    """
    num_frames = emissions.size(0)
    num_tokens = len(tokens)

    trellis = torch.empty((num_frames + 1, num_tokens + 1))
    trellis[0, 0] = 0.0
    trellis[1:, 0] = torch.cumsum(emissions[:, blank_id], dim=0)
    trellis[0, 1:] = -float("inf")

    # Vectorized dynamic programming recurrence across time frames
    for t in range(num_frames):
        trellis[t + 1, 1:] = torch.maximum(
            trellis[t, 1:] + emissions[t, blank_id],
            trellis[t, :-1] + emissions[t, tokens],
        )

    print(f"[5] Built CTC Trellis Dynamic Programming Grid:")
    print(f"    - Trellis Matrix Shape: {tuple(trellis.shape)} (Time x Token Sequence)")
    print(f"    - Alignment Path Log-Likelihood Score: {trellis[-1, -1].item():.2f}")
    return trellis


# ---------------------------------------------------------------------------
# Step 6: Backtrack Viterbi Alignment Path
# ---------------------------------------------------------------------------
def backtrack_viterbi(trellis: torch.Tensor, emissions: torch.Tensor, tokens: List[int], blank_id: int = 0) -> List[Point]:
    """
    Traces backwards from the bottom-right corner of the Trellis to identify
    the optimal frame-to-token alignment sequence.
    """
    t = trellis.size(0) - 1
    j = trellis.size(1) - 1
    path = [Point(token_index=j, time_index=t, score=emissions[t - 1, blank_id].exp().item())]

    while j > 0:
        score_stay = trellis[t - 1, j] + emissions[t - 1, blank_id]
        score_change = trellis[t - 1, j - 1] + emissions[t - 1, tokens[j - 1]]

        if score_change >= score_stay:
            j -= 1
            score = emissions[t - 1, tokens[j]].exp().item()
        else:
            score = emissions[t - 1, blank_id].exp().item()
        t -= 1
        path.append(Point(token_index=j, time_index=t, score=score))

    while t > 0:
        path.append(Point(token_index=j, time_index=t - 1, score=emissions[t - 1, blank_id].exp().item()))
        t -= 1

    # The walk above uses trellis rows: row t is the state after frame t - 1 (row 0 = before any audio).
    # Convert rows to emission frame indices so that time_index * 20 ms is the real time of the frame.
    optimal_path = [Point(token_index=p.token_index, time_index=p.time_index - 1, score=p.score)
                    for p in path[::-1] if p.time_index > 0]
    print(f"[6] Backtracked Optimal Viterbi Path: {len(optimal_path)} points across time")
    return optimal_path


# ---------------------------------------------------------------------------
# Step 7: Merge Repeated Tokens to Word Segments
# ---------------------------------------------------------------------------
def merge_tokens_to_words(
    path: List[Point],
    word_tokens: List[List[int]],
    raw_words: List[str],
    clean_words: List[str],
    sample_rate: int = 16000,
    frame_stride: int = 320,
    source_index: Optional[List[int]] = None
) -> List[WordSegment]:
    """
    Groups frame-level token alignments back into word boundaries and converts
    discrete frame indices into physical timestamps.
    """
    token_to_word = []
    for w_idx, w_toks in enumerate(word_tokens):
        for _ in w_toks:
            token_to_word.append(w_idx)

    word_points = {i: [] for i in range(len(clean_words))}
    for p in path:
        if p.token_index > 0:
            tok_idx = p.token_index - 1
            if tok_idx < len(token_to_word):
                w_idx = token_to_word[tok_idx]
                word_points[w_idx].append(p)

    segments = []
    for w_idx, pts in word_points.items():
        if pts:
            start_frame = pts[0].time_index
            end_frame = pts[-1].time_index + 1
            avg_score = sum(p.score for p in pts) / len(pts)

            start_sec = (start_frame * frame_stride) / sample_rate
            end_sec = (end_frame * frame_stride) / sample_rate

            display_word = raw_words[w_idx] if w_idx < len(raw_words) else clean_words[w_idx]
            segments.append(
                WordSegment(
                    word=display_word,
                    clean_word=clean_words[w_idx],
                    start_frame=start_frame,
                    end_frame=end_frame,
                    start_time=round(start_sec, 3),
                    end_time=round(end_sec, 3),
                    score=avg_score,
                    source_index=source_index[w_idx] if source_index else -1
                )
            )

    print(f"[7] Merged Tokens into {len(segments)} Word Alignment Spans")
    return segments


# ---------------------------------------------------------------------------
# Step 8: Group Words into Balanced Sub-30s Audio Splits
# ---------------------------------------------------------------------------
def create_sub30s_splits(
    word_segments: List[WordSegment],
    total_audio_duration: float,
    max_duration: float = 25.0,
    target_duration: float = 12.0,
    min_duration: float = 4.0,
    original_tokens: Optional[List[str]] = None,
    min_clip: float = 1.0,
    padding: float = 0.05
) -> List[AudioSplit]:
    """
    Groups contiguous words into balanced training splits, preferring natural silence pauses between words.

    Rules:
      - A clip ends at a pause once it is long enough (>= target_duration and a 0.15 s gap,
        or >= min_duration and a 0.40 s gap).
      - A clip ends BEFORE a word that would take it past max_duration, so the words of a clip
        never span more than max_duration (the clip is at most max_duration + 2 * padding, under 30 s).
      - A single word longer than max_duration (a stretch the model cannot read, such as a formula)
        cannot fit in any clip: it is left out, between two clips.
      - A clip shorter than min_clip is merged into the clip before or after it when the result still
        fits in max_duration; otherwise it is left out.
    """
    if not word_segments:
        return []

    # Words that come from the same transcript token (a number written out as words).
    def same_token(a: int, b: int) -> bool:
        sa, sb = word_segments[a].source_index, word_segments[b].source_index
        return sa >= 0 and sa == sb

    # 1. Group word indices into clips.
    groups: List[List[int]] = []
    dropped: List[int] = []
    curr: List[int] = []
    for i, word in enumerate(word_segments):
        if word.end_time - word.start_time > max_duration:
            if curr:
                groups.append(curr)
                curr = []
            dropped.append(i)
            continue
        if curr and word.end_time - word_segments[curr[0]].start_time > max_duration:
            # End the clip before this word. If this word is part of a number written out as
            # several words ("ألف و سبعمية ..."), move the number's earlier words to the next clip too,
            # so a number is never cut in half.
            tail = [j for j in curr if same_token(j, i)]
            head = [j for j in curr if not same_token(j, i)]
            if head and tail and word.end_time - word_segments[tail[0]].start_time <= max_duration:
                groups.append(head)
                curr = tail
            else:
                groups.append(curr)
                curr = []
        curr.append(i)

        seg_duration = word.end_time - word_segments[curr[0]].start_time
        is_last_word = (i == len(word_segments) - 1)
        next_gap = 0.0 if is_last_word else word_segments[i + 1].start_time - word.end_time
        if not is_last_word and same_token(i, i + 1):
            continue  # never end a clip inside a number written out as several words
        if (is_last_word
                or (seg_duration >= target_duration and next_gap >= 0.15)  # natural pause after the target
                or (seg_duration >= min_duration and next_gap >= 0.40)):   # significant silence gap
            groups.append(curr)
            curr = []
    if curr:
        groups.append(curr)

    # 2. Merge clips shorter than min_clip into a neighbour, or leave them out.
    span = lambda g: word_segments[g[-1]].end_time - word_segments[g[0]].start_time
    k = 0
    while k < len(groups):
        g = groups[k]
        if span(g) + 2 * padding >= min_clip:
            k += 1
            continue
        if k > 0 and span(groups[k - 1] + g) <= max_duration:
            groups[k - 1] += g
            del groups[k]
        elif k + 1 < len(groups) and span(g + groups[k + 1]) <= max_duration:
            groups[k + 1] = g + groups[k + 1]
            del groups[k]
        else:
            dropped += g
            del groups[k]

    # 3. Build the splits, with a small padding on both sides.
    splits: List[AudioSplit] = []
    for split_index, g in enumerate(groups):
        curr_words = [word_segments[i] for i in g]
        start_t = max(0.0, curr_words[0].start_time - padding)
        end_t = min(total_audio_duration, curr_words[-1].end_time + padding)
        text_str = " ".join(w.word for w in curr_words)
        text_original = text_str
        if original_tokens and curr_words[0].source_index >= 0:
            first, last = curr_words[0].source_index, curr_words[-1].source_index
            text_original = " ".join(original_tokens[first:last + 1])
        splits.append(
            AudioSplit(
                split_id=split_index,
                text=text_str,
                start_time=round(start_t, 3),
                end_time=round(end_t, 3),
                duration=round(end_t - start_t, 3),
                words=[w.word for w in curr_words],
                wav_filename=f"split_{split_index:04d}.wav",
                txt_filename=f"split_{split_index:04d}.txt",
                text_original=text_original,
                word_indices=list(g)
            )
        )

    print(f"[8] Grouped into {len(splits)} Balanced Sub-30s Training Splits:")
    for s in splits:
        print(f"    - Split {s.split_id:04d} [{s.start_time:5.2f}s -> {s.end_time:5.2f}s | {s.duration:4.1f}s]: {s.text[:50]}...")
    if dropped:
        print(f"    - Left out {len(dropped)} word(s) that fit in no clip: {' '.join(word_segments[i].word for i in sorted(dropped))[:80]}")
    return splits


# ---------------------------------------------------------------------------
# Step 9: Slice and Save Audio Splits & Transcripts to Output Folder
# ---------------------------------------------------------------------------
def save_splits_to_folder(
    waveform: torch.Tensor,
    sample_rate: int,
    splits: List[AudioSplit],
    output_dir: str
):
    """
    Saves each split as an individual .wav and .txt pair, plus manifest.json and metadata.csv.
    """
    os.makedirs(output_dir, exist_ok=True)
    import soundfile as sf

    print(f"\n[9] Slicing and exporting {len(splits)} splits to '{output_dir}'...")

    manifest_records = []
    metadata_rows = []

    for split in splits:
        start_samp = int(split.start_time * sample_rate)
        end_samp = int(split.end_time * sample_rate)
        clip = waveform[:, start_samp:end_samp]

        # 1. Save .wav audio file
        wav_path = os.path.join(output_dir, split.wav_filename)
        sf.write(wav_path, clip.t().numpy(), sample_rate)

        # 2. Save .txt transcript file
        txt_path = os.path.join(output_dir, split.txt_filename)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(split.text + "\n")

        manifest_records.append({
            "split_id": split.split_id,
            "audio_filepath": os.path.abspath(wav_path),
            "text": split.text,
            "text_original": split.text_original,
            "duration": split.duration,
            "start_time": split.start_time,
            "end_time": split.end_time
        })

        metadata_rows.append([split.wav_filename, split.text, f"{split.duration:.2f}"])

    # 3. Save manifest.json
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_records, f, indent=2, ensure_ascii=False)

    # 4. Save metadata.csv (standard LJSpeech / CommonVoice format)
    csv_path = os.path.join(output_dir, "metadata.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_file", "transcript", "duration_sec"])
        writer.writerows(metadata_rows)

    print(f"     -> Successfully exported {len(splits)} .wav audio files and {len(splits)} .txt transcripts!")
    print(f"     -> Generated manifest: {manifest_path}")
    print(f"     -> Generated CSV:      {csv_path}\n")


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="CTC Forced Aligner for Sub-30s Speech Dataset Segmentation."
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to input audio file (.wav, .mp3, .flac)."
    )
    parser.add_argument(
        "--transcript",
        type=str,
        required=True,
        help="Transcript text string OR path to transcript text file (.txt)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output_splits",
        help="Output folder to store audio splits, .txt transcripts, and manifest."
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=25.0,
        help="Maximum duration (seconds) per output split (default: 25.0s, strictly <30s)."
    )
    parser.add_argument(
        "--target-duration",
        type=float,
        default=12.0,
        help="Target duration (seconds) per output split (default: 12.0s)."
    )
    parser.add_argument(
        "--lang",
        "--language",
        dest="lang",
        type=str,
        default=None,
        help="Language code according to ISO-639-3 (e.g. 'ara' for Arabic, 'ary' for Moroccan Darija, 'eng' for English). "
             "When set to a non-English language, uroman is used to transliterate native text into MMS character tokens."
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
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device ('cuda' or 'cpu')."
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    print("\n" + "=" * 65)
    print(" CTC FORCED ALIGNMENT & SUB-30s DATASET SEGMENTATION")
    print("=" * 65)

    # 1. Load Audio
    waveform, sample_rate = load_audio(args.audio, target_sr=16000)
    total_audio_sec = waveform.shape[1] / sample_rate

    # 2. Load Alignment Model
    model, dictionary = load_alignment_model(device=args.device)
    blank_id = dictionary["<blank>"]

    # 3. Extract Acoustic Frame Emissions (Sliding Window to prevent OOM)
    emissions = extract_emissions(model, waveform, device=args.device)

    # 4. Clean & Tokenize Transcript
    raw_words, clean_words, word_tokens, tokens, original_tokens, source_index = tokenize_transcript(
        args.transcript, dictionary, language=args.lang,
        numbers_to_words=args.numbers_to_words, return_original=True
    )

    # Stop with a clear message instead of crashing when there is nothing to align
    if len(tokens) == 0:
        sys.exit("[ERROR] The transcript has no letters the model knows (empty, or only digits/symbols). Nothing to align.")
    if emissions.shape[0] < len(tokens):
        sys.exit(f"[ERROR] The transcript is too long for this audio: {len(tokens)} letters but only "
                 f"{emissions.shape[0]} frames of 20 ms. Each letter needs at least one frame; "
                 f"check that the transcript matches the audio.")

    # 5. Build CTC Trellis Dynamic Programming Matrix
    trellis = build_trellis(emissions, tokens, blank_id=blank_id)

    # 6. Backtrack Optimal Viterbi Alignment Path
    path = backtrack_viterbi(trellis, emissions, tokens, blank_id=blank_id)

    # 7. Merge Tokens to Word Segments with Exact Timestamps
    word_segments = merge_tokens_to_words(
        path=path,
        word_tokens=word_tokens,
        raw_words=raw_words,
        clean_words=clean_words,
        sample_rate=sample_rate,
        frame_stride=320,
        source_index=source_index
    )

    # 8. Group Words into Balanced Sub-30s Audio Splits
    splits = create_sub30s_splits(
        word_segments=word_segments,
        total_audio_duration=total_audio_sec,
        max_duration=args.max_duration,
        target_duration=args.target_duration,
        original_tokens=original_tokens
    )

    # 9. Slice and Export Audio Splits & Matching .txt Transcripts to Output Folder
    save_splits_to_folder(
        waveform=waveform,
        sample_rate=sample_rate,
        splits=splits,
        output_dir=args.output_dir
    )

    print(f"{'='*65}")
    print(f"[SUCCESS] Dataset segmentation complete! Output saved to: {os.path.abspath(args.output_dir)}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
