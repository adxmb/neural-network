# Design notes

## Goal

Classify English accents from short audio clips. The classifier is a neural network
written from scratch in NumPy. The project measures it on speakers it has never heard,
compares it with simple baselines, and serves it through a web page and an HTTP API.
The first version knew three accents. The current version knows nine, including New
Zealand and Australian.

## Pipeline

audio file -> mono 16 kHz (first 8 s) -> WavLM layers 1 to 8 -> mean over time (768
values) -> standardise -> NumPy network -> softmax probabilities -> FastAPI response ->
web page

## Decisions

**Pretrained features.**
The first version used MFCC statistics (80 values for each clip). They gave 0.536
balanced accuracy for three accents on VCTK. On GLOBE they failed: balanced accuracy was
0.42 for 3 accents, 0.22 for 5 accents (chance 0.20) and 0.14 for 10 accents (chance
0.10). I did not test why. Different microphones and rooms are a likely cause. The
features of the pretrained model WavLM (`microsoft/wavlm-base-plus`) worked. WavLM was
trained on about 94,000 hours of audio without accent labels (Libri-Light, GigaSpeech
and VoxPopuli). It is not changed here. The classifier is still my NumPy network. The
cost: the features are no longer from scratch, and the speech model is large.

**Layer and pooling.**
WavLM gives 13 outputs (the input and 12 layers). I tried layers 2, 4, 6, 8, 10 and 12
with the 9 accents, and averaged each one over time. Balanced accuracy: 0.273, 0.350,
0.409, 0.424, 0.412 and 0.391. Layers 6 to 10 are equal within the noise (±0.03 to
±0.05). I chose layer 8. The mean over time loses timing and rhythm. The model keeps
only the first 8 layers, because later layers are not used. A test showed that the cut
model gives the same vector as the full model (difference 0.0).

**Speech model on a small host.**
The service must run on Render's free host with 512 MB of memory. PyTorch with
Transformers and librosa used 328 MB just to import, before the model loaded. The
service therefore uses ONNX Runtime with a model file and no PyTorch. The fp32 ONNX file
(264 MB) gave the same vectors as PyTorch (cosine 1.0000), but its peak memory was
512 MB. I made an int8 file in two ways:

| int8 method                                        | File  | Cosine with PyTorch (lowest / mean) |
| -------------------------------------------------- | ----- | ----------------------------------- |
| All operations                                     | 67 MB | 0.155 / 0.832                       |
| Matrix multiplies only, one scale for each tensor  | 94 MB | 0.985 / 0.988                       |
| Matrix multiplies only, one scale for each channel | 94 MB | 0.997 / 0.998                       |

The first method also rounds the small convolution layers at the start of WavLM, and
they are sensitive. The last method is the shipped file. With its vectors, the
cross-validation scores 0.425 and 0.427 balanced accuracy (seeds 42 and 7). With the
PyTorch vectors it scored 0.424 and 0.430. The int8 file does not change the accuracy.

Memory grows with the length of the clip, so the service uses only the first 8 seconds
of each clip. All training clips are 8.7 seconds or shorter. In one test (memory pool
off, one thread), the peak memory of the process was 301 MB for an 8 second clip and
388 MB for a 15 second clip. Another test gave higher numbers for the same 8 second clip
(407 MB), and I did not find the reason. The container test below is the safety check,
not a single number. The service handles one clip at a time, so two clips never use
memory together.

**Speaker-independent evaluation.**
A random split of clips puts the same speaker in training and in test. The model can
then recognise the voice instead of the accent, and the accuracy looks too high. All
splits keep each speaker in one set only. The final numbers come from 5-fold
cross-validation. It is grouped by speaker and balanced by accent. Each fold tests 115
speakers. In each fold, 20% of the training speakers are held out for early stopping.

**Balanced accuracy and class weights.**
The nine classes have 262 to 350 clips. They are almost equal, so plain accuracy is
close to balanced accuracy. Always answering "Canadian" scores 0.123. Balanced accuracy
is the mean recall over the classes. Guessing scores 0.111 for any class sizes. The
training loss gives each class the same total weight, and so does the logistic
regression baseline. A test compares the weighted gradients with numerical gradients.

**Network.**
One hidden layer with ReLU, He initialisation, softmax output, L2 regularisation,
minibatch SGD, and early stopping on the validation loss. The network, the standardiser
and the cross-validation code are the same as in the first version. A test compares the
analytic gradients with numerical gradients.

**Baselines.**
Each run reports the majority class and a logistic regression on the same features.
The network is only useful if it beats them.

**Final model.**
The shipped model trains on all speakers, except a random 20% of speakers that are used
only for early stopping (460 training speakers and 115 early-stopping speakers). It uses
the settings that cross-validation chose. The numbers from the early-stopping speakers
(balanced accuracy 0.416) are too optimistic, because they select the weights. The
cross-validation summary is the honest estimate, and `artifacts/metrics.json` stores it
next to the model.

**Model files.**
`artifacts/model.npz` holds the network weights, the scaler values and the class names
together. A network cannot be used with the wrong label order. The speech model is in
`artifacts/embedder/` (`wavlm.onnx` and `meta.json`, which stores the sample rate and
the normalisation). The service refuses to start if the network and the speech model do
not have the same number of values.

**Confidence.**
The confidence is the highest probability. I checked it with cross-validation. Every
clip was scored by a model that had not seen its speaker (`scripts/calibration.py`). The
accuracy rises with the confidence (see the table below). The web page shows a warning
below 0.35. It shows the warning for 47% of the clips. The accuracy is 27% below this
value and 57% above it. The old rule (below 0.50) would show it for 73% of the clips.

**Serving.**
Training is a separate script. The API checks each upload (empty, too large, not audio)
and uses a unique temporary file for each request. It reads only the first 8 seconds
from the file. The web page is one HTML file that FastAPI serves at `/`. The browser
decodes the audio and converts it to 16 kHz mono WAV, so the server needs no `ffmpeg`.

**Deployment.**
A Docker image runs the service. GitHub Actions runs the tests, then builds the image,
starts it and calls `/health` and `/`. Render builds the same `Dockerfile` from the
`main` branch. The free host sleeps when idle, so the web page tells the visitor when
the server is starting. I tested the image with Render's limit (512 MB). After three
requests with 15 second clips, it used 236 MiB, and it was not stopped for lack of
memory. One 8 second clip takes about 0.7 seconds on one thread.

## Results

Dataset: 575 speakers, 2,843 clips, 9 accents (see `dataset.md`). Chance is 0.111.

Final settings: hidden 64, learning rate 0.05, L2 0.1, batch size 32, patience 30,
class weights on, seed 42. The features come from layer 8 of WavLM (int8 ONNX file).

5-fold cross-validation, grouped by speaker (mean ± std over 5 folds):

| Model                          | Balanced accuracy | Accuracy      |
| ------------------------------ | ----------------- | ------------- |
| Majority class                 | 0.111 ± 0.000     | 0.123 ± 0.001 |
| Logistic regression            | 0.362 ± 0.041     | 0.361 ± 0.041 |
| NumPy network (final settings) | 0.425 ± 0.027     | 0.427 ± 0.027 |

Plain accuracy for each fold (each fold tests 115 speakers):

| Fold | Test clips | Network | Logistic regression | Majority |
| ---- | ---------- | ------- | ------------------- | -------- |
| 1    | 569        | 0.429   | 0.348               | 0.123    |
| 2    | 568        | 0.380   | 0.296               | 0.123    |
| 3    | 567        | 0.439   | 0.377               | 0.122    |
| 4    | 570        | 0.447   | 0.402               | 0.125    |
| 5    | 569        | 0.438   | 0.383               | 0.123    |

`train.py --cv` also writes the pooled confusion matrix and the per-class precision and
recall to `artifacts/cv_metrics.json`.

### Each accent

Pooled over the 5 folds:

| Accent      | Precision | Recall | F1    | Clips |
| ----------- | --------- | ------ | ----- | ----- |
| American    | 0.276     | 0.265  | 0.270 | 313   |
| Australian  | 0.512     | 0.568  | 0.538 | 340   |
| Canadian    | 0.345     | 0.406  | 0.373 | 350   |
| English     | 0.417     | 0.425  | 0.421 | 306   |
| Filipino    | 0.465     | 0.492  | 0.478 | 333   |
| Irish       | 0.452     | 0.455  | 0.453 | 332   |
| New Zealand | 0.353     | 0.234  | 0.282 | 303   |
| Scottish    | 0.538     | 0.462  | 0.497 | 262   |
| South Asian | 0.482     | 0.520  | 0.500 | 304   |

The main confusions (share of the clips of the true accent):

| True accent | Called      | Clips           |
| ----------- | ----------- | --------------- |
| New Zealand | Australian  | 95 of 303 (31%) |
| New Zealand | New Zealand | 71 of 303 (23%) |
| American    | Canadian    | 75 of 313 (24%) |
| American    | American    | 83 of 313 (27%) |
| Canadian    | American    | 51 of 350 (15%) |
| Canadian    | Filipino    | 49 of 350 (14%) |
| Irish       | Filipino    | 44 of 332 (13%) |
| Irish       | Canadian    | 41 of 332 (12%) |
| Australian  | English     | 44 of 340 (13%) |
| Australian  | New Zealand | 25 of 340 (7%)  |

### Confidence

Every clip scored by a model that did not see its speaker (`scripts/calibration.py`,
accuracy 0.427 overall):

| Confidence   | Share of clips | Accuracy |
| ------------ | -------------- | -------- |
| below 0.25   | 20%            | 22%      |
| 0.25 to 0.35 | 27%            | 30%      |
| 0.35 to 0.45 | 20%            | 42%      |
| 0.45 to 0.55 | 12%            | 53%      |
| 0.55 to 0.70 | 10%            | 64%      |
| 0.70 or more | 10%            | 82%      |

### Number of accents

More accents make the task harder. Balanced accuracy of the network and of logistic
regression (WavLM layer 8, PyTorch vectors, seed 42, same folds for each row):

| Accents                         | Network | Logistic regression |
| ------------------------------- | ------- | ------------------- |
| 3 (American, English, Scottish) | 0.644   | 0.622               |
| 6                               | 0.481   | 0.422               |
| 9                               | 0.424   | 0.369               |
| 10 (9 and German non-native)    | 0.403   | 0.334               |

A second seed (7) gave results within 0.007 of these for every row.

### Network settings

I tried hidden sizes 64, 128 and 256 with L2 0.03, 0.1 and 0.3. L2 0.1 was best. The
hidden size made no real difference: the best setting (hidden 128, L2 0.1) scored 0.432,
and the default (hidden 64) scored 0.424. I kept the default.

### First version (VCTK, three accents, MFCC features)

The first model used 74 speakers (English 33, American 22, Scottish 19) with 30 clips
for each speaker, 2,220 clips in total. Chance was 0.333. Same cross-validation, 15
test speakers in each fold:

| Model                          | Balanced accuracy | Accuracy      |
| ------------------------------ | ----------------- | ------------- |
| Majority class                 | 0.333 ± 0.000     | 0.446 ± 0.030 |
| Logistic regression            | 0.545 ± 0.081     | 0.552 ± 0.079 |
| NumPy network (final settings) | 0.536 ± 0.072     | 0.515 ± 0.077 |

On those features, the network and logistic regression were equal within the noise.
Strong L2 regularisation raised the balanced accuracy of the network from 0.458 (L2
0.001) to 0.536 (L2 0.1). At L2 1.0 the network always gave one answer. Without class
weights, the network scored 0.471 plain accuracy, only 0.025 above the majority class.
I chose L2 on the same folds that I report, so 0.536 was slightly too good. These
numbers are not comparable with the tables above. The dataset and the classes are
different.

### Findings

1. The model is clearly above chance. The network scores 0.425 balanced accuracy, and
   guessing scores 0.111. This is 3.8 times the chance level, with nine classes.
2. The network is better than logistic regression in all 5 folds. The gap is 0.063
   balanced accuracy. With the MFCC features the two were equal. A likely reason is
   that the new features hold more information for the hidden layer to use. I did not
   test this.
3. The accents are not equal. Australian, South Asian and Filipino are the easiest.
   New Zealand is the hardest. 31% of the New Zealand clips are called Australian, and
   only 23% are right. American and Canadian are close to each other: 24% of the
   American clips are called Canadian.
4. The confidence value is useful. The model is right for 82% of the clips with 0.70 or
   more confidence, and for 27% below 0.35.
5. More accents lower the score, from 0.644 with 3 accents to 0.424 with 9.
6. The number of test speakers matters. With 115 speakers in each fold, the spread
   between folds is ±0.027. In the first version, with 15 speakers, it was ±0.072.
7. The int8 speech model does not change the accuracy (0.425 and 0.427, against 0.424
   and 0.430 with PyTorch vectors).
8. I chose the layer on the same folds that I report. The gain is therefore slightly
   too good. Layers 6 to 10 are equal within the noise, and a second seed gave the same
   result.
9. The mean over time loses timing and rhythm. Other ways to combine the layers could
   help. I have not tested them.

## Limits

- The model has nine accents. Southern African is not included (10 speakers in the
  GLOBE test split).
- The labels come from GLOBE and are coarse. I did not check them.
- The training audio was filtered and enhanced by the makers of GLOBE. Recordings from
  the web page are not. The accuracy on live recordings can be lower. I have not
  measured it.
- The data has about 65 speakers for each accent and about 5 clips for each speaker.
  Results vary by about 0.03 between folds.
- New Zealand and American are weak. The model mixes New Zealand with Australian.
- The speech model was pretrained by Microsoft on English audio. Its biases are not
  tested here.
- The service uses only the first 8 seconds of each clip.
- The free host sleeps when idle. The first request can take up to a minute.

## Next steps

- Test the nine-accent model on VCTK speakers of the same accents. This is data from a
  different source, and it would show if the score holds outside GLOBE.
- Measure the accuracy on recordings from the web page, made with real microphones.
- Nested cross-validation for the layer and the L2 choice, so the reported number is not
  optimistic.
- Add Southern African and more New Zealand speakers from GLOBE's train split. This
  needs a targeted download.
- Try other ways to combine the layers of WavLM, to keep timing information.
