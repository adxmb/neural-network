# Accent Recognition

Classifies English accents from a short voice clip. It knows nine accents. A pretrained
speech model (WavLM) turns the audio into 768 numbers. A neural network written from
scratch in NumPy, with no deep-learning framework, then picks the accent. It runs as a
web service with a browser interface.

**Live demo:** https://accent-recognition-z77z.onrender.com

<p align="center">
  <img src="docs/images/interface.png" alt="The accent recognition web page showing a result" width="420">
</p>

The demo runs on a free host. If no one has used it for a while, the first request can
take up to a minute.

## Results

The model knows nine accents: American, Australian, Canadian, English, Filipino, Irish,
New Zealand, Scottish and South Asian. It is tested on speakers it never saw during
training. Each score is the mean over 5 folds, with the standard deviation.

| Model                                | Balanced accuracy | Accuracy      |
| ------------------------------------ | ----------------- | ------------- |
| Majority class (always one answer)   | 0.111 ± 0.000     | 0.123 ± 0.001 |
| Logistic regression (scikit-learn)   | 0.362 ± 0.041     | 0.361 ± 0.041 |
| **NumPy neural network (this repo)** | **0.425 ± 0.027** | 0.427 ± 0.027 |

- Data: 2,843 clips from 575 speakers (GLOBE corpus, test split). See `docs/dataset.md`.
- Balanced accuracy is the mean recall over the nine accents. Random guessing scores
  0.111.
- The network scores higher than logistic regression in all 5 folds.
- Recall is highest for Australian (0.57), South Asian (0.52) and Filipino (0.49). It is
  lowest for New Zealand (0.23) and American (0.27). The model calls 31% of the New
  Zealand clips Australian, and 24% of the American clips Canadian.
- The confidence value is informative. When it is 0.70 or more (10% of the clips), the
  model is right for 82% of them. When it is below 0.35 (47% of the clips), it is right
  for 27%. The web page shows a warning below 0.35.

See `docs/design.md` for the full results and the decisions behind them.

## How it works

```
audio -> 16 kHz mono (first 8 s) -> WavLM, layer 8 -> 768 values -> standardise
      -> NumPy network -> probabilities
```

- **Features.** Each clip goes through the first 8 layers of WavLM
  (`microsoft/wavlm-base-plus`). The mean over time of the layer 8 output gives 768
  values for any clip length. WavLM was trained on audio only. It did not see accent
  labels, and this project does not change it.
- **Speech model file.** WavLM runs in ONNX Runtime, as an int8 file of 94 MB in
  `artifacts/embedder/`. The service does not need PyTorch. This keeps the memory low
  enough for a free host with 512 MB.
- **Network.** One hidden layer (64 units, ReLU), softmax output, L2 penalty, minibatch
  SGD, early stopping and class weights. A test compares the gradients with numerical
  gradients.
- **Evaluation.** No speaker is in both the training and the test data. Cross-validation
  is grouped by speaker and balanced by accent.
- **Web page.** The browser records or loads audio and converts it to 16 kHz mono WAV.
  The server needs no `ffmpeg`. The server uses the first 8 seconds of each clip.

## Want to run it locally?

With Docker, build the development image and run the tests:

```bash
docker build -f Dockerfile.dev -t accent-dev .
docker run --rm -v "$PWD":/work accent-dev pytest -q
```

Run the production image:

```bash
docker build -t accent-recognition .
docker run --rm -p 8000:8000 accent-recognition
```

Open http://localhost:8000. The repository includes the trained network in
`artifacts/model.npz` and the speech model in `artifacts/embedder/`.

Call the API directly:

```bash
curl -X POST -F "file=@clip.wav" http://localhost:8000/predict
```

```json
{
    "accent": "australian",
    "confidence": 0.6,
    "probabilities": {
        "american": 0.02,
        "australian": 0.6,
        "canadian": 0.02,
        "english": 0.12,
        "filipino": 0.01,
        "irish": 0.02,
        "new-zealand": 0.16,
        "scottish": 0.03,
        "south-asian": 0.01
    }
}
```

The numbers in the example are rounded.

## Train it again

The scripts that make the data and the speech model file need PyTorch and other large
packages. They run in a separate image:

```bash
docker build -f Dockerfile.embed -t accent-embed .
```

Add this to every command below: `docker run --rm -v "$PWD":/work accent-embed`

```bash
# 1. Build the dataset from GLOBE (reads only the selected clips)
python scripts/prepare_globe.py --out dataset_globe_all

# 2. Export WavLM (cut after layer 8) to ONNX, then make the int8 variants
python scripts/export_onnx.py --data dataset_globe_all --out experiments/onnx
python scripts/quantise_variants.py --onnx-dir experiments/onnx --data dataset_globe_all

# 3. One 768-value vector for each clip, made with the shipped ONNX file
python scripts/make_embeddings_onnx.py --data dataset_globe_all \
    --onnx experiments/onnx/wavlm_q_matmul_pc.onnx \
    --meta experiments/onnx/meta.json --out experiments/emb_onnx.npz

# 4. Cross-validation (the honest estimate)
python scripts/train.py --features-file experiments/emb_onnx.npz --layer 0 \
    --accents american english scottish irish australian new-zealand canadian \
    south-asian filipino --cv 5 --balanced --seed 42

# 5. Train the network that the service uses (same options, but --final)
python scripts/train.py --features-file experiments/emb_onnx.npz --layer 0 \
    --accents american english scottish irish australian new-zealand canadian \
    south-asian filipino --final --seed 42

# 6. Put the speech model next to the network
mkdir -p artifacts/embedder
cp experiments/onnx/wavlm_q_matmul_pc.onnx artifacts/embedder/wavlm.onnx
cp experiments/onnx/meta.json artifacts/embedder/meta.json
```

Step 5 trains on all speakers, except 20% that are used only for early stopping. It
writes `artifacts/model.npz` and `artifacts/metrics.json`. Step 4 writes the numbers in
`artifacts/cv_metrics.json`. Run step 4 before step 5, because step 5 copies the
cross-validation summary into `metrics.json`. See `docs/dataset.md` for the data.

`scripts/calibration.py` gives the table of accuracy for each confidence level.

## Project layout

| Path                                                    | Purpose                                                                   |
| ------------------------------------------------------- | ------------------------------------------------------------------------- |
| `src/accent_recognition/embedder.py`                    | Reads audio and makes the 768 values with the ONNX model                  |
| `src/accent_recognition/embeddings.py`                  | Loads saved vectors for training and cross-validation                     |
| `src/accent_recognition/model.py`                       | NumPy network, class weights, early stopping, save and load               |
| `src/accent_recognition/evaluate.py`                    | Accuracy, balanced accuracy, confusion matrix, baselines                  |
| `src/accent_recognition/cv.py`                          | Cross-validation grouped by speaker                                       |
| `src/accent_recognition/app.py`                         | FastAPI service: `/`, `/predict`, `/health`                               |
| `src/accent_recognition/static/`                        | The web page                                                              |
| `src/accent_recognition/features.py`, `data.py`         | MFCC features and VCTK loading (first version of the model)               |
| `scripts/prepare_globe.py`                              | Builds the dataset from GLOBE                                             |
| `scripts/export_onnx.py`, `quantise_variants.py`        | Make the ONNX speech model and its int8 variants                          |
| `scripts/make_embeddings.py`, `make_embeddings_onnx.py` | Make one vector for each clip                                             |
| `scripts/train.py`                                      | Single split, cross-validation and final training                         |
| `scripts/calibration.py`                                | Accuracy for each level of confidence                                     |
| `scripts/measure_onnx.py`                               | Memory and time of the ONNX model                                         |
| `artifacts/`                                            | The network (`model.npz`), the speech model (`embedder/`) and the results |
| `tests/`                                                | Gradient check, training, embedder, API and web page tests                |
| `Dockerfile`, `Dockerfile.dev`, `Dockerfile.embed`      | Production image, development image, data and export image                |
| `render.yaml`                                           | Deployment settings for Render                                            |
| `.github/workflows/ci.yml`                              | Runs the tests, then builds and smoke-tests the Docker image              |
| `docs/`                                                 | Dataset notes and design notes                                            |

## Deployment

Every push runs the tests in GitHub Actions. A second job builds the Docker image,
starts it, and calls `/health` and `/`. Render builds the same `Dockerfile` from the
`main` branch and deploys each push. The free host has 512 MB of memory. A test
container with this limit used about 240 MB after three requests with 15 second clips,
and it was not stopped for lack of memory. The service handles one clip at a time. One
clip of 8 seconds takes about 0.7 seconds on one thread.

## Limits

- The model knows nine accents. Southern African is not included, because GLOBE's test
  split has only 10 speakers for it.
- The accent labels come from GLOBE and are coarse. Speakers with one label differ a
  lot. I did not check the labels.
- The training audio was filtered and enhanced by the makers of GLOBE. A microphone
  recording from the web page is different. The accuracy on live recordings can be lower
  than the scores above. I have not measured it.
- New Zealand and American are the weakest accents. The model mixes New Zealand with
  Australian, and American with Canadian.
- The data has about 65 speakers for each accent and about 5 clips for each speaker. The
  score changes by about 0.03 from fold to fold.
- I chose the layer of WavLM on the same folds that I report. The score is slightly too
  good.
- The speech model is not mine. Only the classifier is written from scratch.
- This is a lightweight demo. It is not a reliable tool.

## Data and credits

- **GLOBE.** Wang, W., Song, Y., and Jha, S. (2024). GLOBE: A High-quality English
  Corpus with Global Accents for Zero-shot Speaker Adaptive Text-to-Speech.
  arXiv:2406.14875. Dataset: https://huggingface.co/datasets/MushanW/GLOBE
  (DOI 10.57967/hf/2715). Licence: CC0 1.0. GLOBE is built from Mozilla Common Voice.
  This project uses the test split. The audio is not stored in this repository.
- **WavLM.** Chen, S., Wang, C., Chen, Z., et al. (2022). WavLM: Large-Scale
  Self-Supervised Pre-Training for Full Stack Speech Processing. arXiv:2110.13900.
  Model: `microsoft/wavlm-base-plus`. Licence: CC BY-SA 3.0
  (https://creativecommons.org/licenses/by-sa/3.0/legalcode). The file
  `artifacts/embedder/wavlm.onnx` is a modified copy of this model (first 8 layers,
  int8 weights). It is licensed under CC BY-SA 3.0. See
  `artifacts/embedder/NOTICE.md`. Microsoft does not endorse this project.
- **VCTK.** The first version of the model used the CSTR VCTK Corpus, version 0.92.
  Yamagishi, J., Veaux, C., and MacDonald, K. (2019). University of Edinburgh.
  https://doi.org/10.7488/ds/2645. Licence: CC BY 4.0.

## Licence

The folder `artifacts/embedder/` holds a modified copy of WavLM. It is licensed under
CC BY-SA 3.0 (see `artifacts/embedder/NOTICE.md`). The data and the speech model have
their own licences (see "Data and credits").
