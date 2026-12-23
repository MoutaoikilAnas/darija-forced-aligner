# Darija Forced Aligner

Cut long Moroccan Darija recordings into clips under 30 seconds, each with its own text, ready for ASR (speech recognition) training.

You give it an audio and its full transcript. It uses Meta's MMS forced-alignment model to find when each word is spoken, then cuts the audio between words. We used it to turn 14 hours of Darija Wikipedia articles read aloud into 2,295 clips.

**Blog post:** [how it works, step by step](https://anasmtk.dev/posts/darija-forced-alignment/) · **Examples in the browser:** [CTC Aligner](https://anasmtk.dev/tools/ctc-aligner/)

## Install

```bash
git clone https://github.com/MoutaoikilAnas/darija-forced-aligner.git
cd darija-forced-aligner/ctc_forced_aligner
pip install -r requirements.txt
```

The first run downloads the MMS model (1.2 GB) to `~/.cache/ctc_alignment_mling_uroman`. A GPU is used if there is one; otherwise it runs on the CPU.

## Align one audio

`sample_darija.wav` (42 s) and its transcript are included:

```bash
python align.py \
  --audio sample_darija.wav \
  --transcript sample_darija.txt \
  --lang ary \
  --output-dir darija_clips
```

This gives 2 clips. The output folder contains:

- `split_0000.wav`, `split_0000.txt`, ...: each clip and its text
- `manifest.json`: every clip with its text, duration, and start and end time in the original audio. `text` is what was aligned; `text_original` is the transcript as written
- `metadata.csv`: file name, text and duration

## Align a whole dataset

```bash
python align_dataset.py \
  --manifest my_dataset.jsonl \
  --output-dir out \
  --lang ary
```

The manifest is a `.jsonl`, `.json` or `.csv` file with one record per audio:

```json
{"audio_filepath": "audio/article_1.wav", "text": "the full transcript of this audio"}
```

Clips go to `out/wavs/`, with `train.json`, `val.json` and `test.json` next to them. All the clips of one audio stay in the same split. The default is 70/10/20; change it with `--train-ratio`, `--val-ratio` and `--test-ratio`.

## How it cuts

- A clip ends at a pause once it is long enough, or just before a word that would take it past `--max-duration` (25 s by default). It never cuts inside a word.
- Each clip keeps 0.05 s of extra audio on both sides.
- Numbers are written out as Darija words before alignment, because the model only knows letters: `1792` becomes `ألف و سبعمية و تنين و تسعين`. To keep digits, add `--no-numbers-to-words`; they are then left out of `text`.
- Arabic script is romanized with [uroman](https://github.com/isi-nlp/uroman) before it reaches the model. To see that step on its own, run `python romanize_example.py`.

For another language, change `--lang` to its ISO 639-3 code. Writing numbers as words in English, French or Standard Arabic needs `pip install num2words`.

## What's in the repository

| Path | What it is |
| --- | --- |
| `ctc_forced_aligner/align.py` | Aligns and cuts one audio |
| `ctc_forced_aligner/align_dataset.py` | Does the same for a whole dataset |
| `ctc_forced_aligner/numbers_to_words.py` | Writes numbers as Darija words |
| `ctc_forced_aligner/romanize_example.py` | Shows the uroman step on one sentence |

## Datasets

- [Moroccan-Darija-ASR-Wikipedia](https://huggingface.co/datasets/anasmoutaoikil/Moroccan-Darija-ASR-Wikipedia): the full audios with their texts
- [Moroccan-Darija-ASR-Wikipedia-Aligned](https://huggingface.co/datasets/anasmoutaoikil/Moroccan-Darija-ASR-Wikipedia-Aligned): the clips made with this aligner

## Licence

The code is under the [MIT licence](LICENSE).

Meta's [MMS](https://github.com/facebookresearch/fairseq/tree/main/examples/mms) model and code are under CC BY-NC 4.0 (non-commercial). The model weights are downloaded, not included here, and `load_alignment_model` in `align.py` follows the MMS loading code.
