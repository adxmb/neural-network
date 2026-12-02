# Dataset

## Source

- Corpus: GLOBE (Wang, Song and Jha, 2024). A corpus of English speech with many accents.
  It is built from Mozilla Common Voice. The paper describes 535 hours of speech from
  23,519 speakers with 164 accents, filtered and enhanced by the authors.
- Download: https://huggingface.co/datasets/MushanW/GLOBE (DOI: 10.57967/hf/2715)
- Paper: arXiv:2406.14875
- Licence: CC0 1.0 (public domain dedication)
- Split used: `test` (5,460 clips). The `train` split is 47.6 GB and cannot be read for
  one accent at a time, so I did not use it.
- Accessed: November 2026
- Citation: Wang, W., Song, Y., & Jha, S. (2024). GLOBE: A High-quality English Corpus
  with Global Accents for Zero-shot Speaker Adaptive Text-to-Speech. arXiv:2406.14875.

The audio is not stored in this repository. The folders `dataset_globe_all/`,
`dataset_vctk/`, `experiments/` and `.cache/` are in `.gitignore`.

## Selection

- Accent labels: the `accent` field of GLOBE. `prepare_globe.py` turns each label into a
  short folder name (for example, "India and South Asia (India, Pakistan, Sri Lanka)"
  becomes `south-asian`). The folder `english` holds the England accent, and `american`
  holds the United States accent.
- Accents used: American, Australian, Canadian, English, Filipino, Irish, New Zealand,
  Scottish and South Asian.
- Accents left out of the model:
    - German non-native. It is not a regional accent of English like the others. The
      folder exists in `dataset_globe_all/`, and the scripts can skip it.
    - Southern African. The test split has only 10 speakers (62 clips). That is too few
      for a test on speakers the model has not seen.
- The test split has about 100 speakers for each of Australian, New Zealand, Canadian,
  India and South Asia, Filipino, England and United States. Irish has 73 speakers and
  Scottish has 67.
- Speakers: up to 65 for each accent, chosen at random. A speaker needs at least 3 clips.
- Clips: up to 8 for each speaker (most speakers have about 5). A clip needs at least
  1.0 s.

| Accent      | Clips |
| ----------- | ----- |
| American    | 313   |
| Australian  | 340   |
| Canadian    | 350   |
| English     | 306   |
| Filipino    | 333   |
| Irish       | 332   |
| New Zealand | 303   |
| Scottish    | 262   |
| South Asian | 304   |

Total: 2,843 clips from 575 speakers (about 4.9 clips for each speaker).

The classes have similar sizes. Always answering "Canadian" is right for 12.3% of the
clips. The main metric is still balanced accuracy, and the training loss uses class
weights. See `design.md`.

## Preparation

- GLOBE audio has a sample rate of 24 kHz. The script converts each clip to mono 16 kHz,
  16-bit WAV, because WavLM needs 16 kHz input.
- Each clip is one GLOBE utterance. Clips are not re-cut.
- Filenames are `<speaker>_<number>.wav`. The speaker is the prefix before the first
  underscore. Training, validation and test data never share a speaker.
- `manifest.csv` in the dataset folder lists every clip with its speaker and accent.
- The script reads the accent and speaker of every row first, then it downloads the audio
  of the selected clips only. It stops if the output folder is not empty. Do not use
  `--force`, because it mixes old and new data.

Rebuild (the test split is about 0.5 GB):

    python scripts/prepare_globe.py --out dataset_globe_all

## Known limits

- The data is read speech from Common Voice contributors. It says little about natural
  speech.
- GLOBE's authors filtered and enhanced the audio. A phone or laptop recording on the
  web page is different. The model has not been tested on such audio.
- Accent labels are coarse. The paper does not describe how the labels were checked,
  and I did not check them. Speakers with one label differ a lot.
- Each accent has about 65 speakers with about 5 clips each. In each cross-validation
  fold, 115 speakers are tested. Results change by about 0.03 between folds (see
  `design.md`).
- The same speaker can have clips with different microphones and rooms. The splits keep
  each speaker in one set only.
- Many Common Voice speakers read the same sentences. The model could learn the text
  instead of the accent. This is not tested.

## Earlier data: VCTK (first version of the model)

The first version of the model used the CSTR VCTK Corpus, version 0.92. It knew three
accents: English (33 speakers), American (22) and Scottish (19), with 30 clips for each
speaker, 2,220 clips in total. VCTK has too few speakers of Canadian, Australian, New
Zealand, Indian and South African accents (1 to 8 each) for a test on new speakers.
This is why the project moved to GLOBE.

- Download: https://datashare.ed.ac.uk/handle/10283/3443 (DOI: 10.7488/ds/2645)
- Licence: CC BY 4.0. Attribution is required.
- Citation: Yamagishi, J., Veaux, C., & MacDonald, K. (2019). CSTR VCTK Corpus:
  English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92).
  University of Edinburgh. The Centre for Speech Technology Research (CSTR).
  https://doi.org/10.7488/ds/2645

`scripts/prepare_dataset.py` builds this dataset. The current model does not use it.
