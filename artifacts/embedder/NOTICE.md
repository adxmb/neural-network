# WavLM speech model (modified copy)

`wavlm.onnx` is a modified copy of WavLM Base+ (`microsoft/wavlm-base-plus`).

- Original work: WavLM Base+, by Microsoft (Chen, S., Wang, C., Chen, Z., et al., 2022).
  "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing",
  arXiv:2110.13900.
- Source: https://huggingface.co/microsoft/wavlm-base-plus and
  https://github.com/microsoft/UniSpeech
- Licence of the original: Creative Commons Attribution-ShareAlike 3.0 Unported
  (CC BY-SA 3.0), https://creativecommons.org/licenses/by-sa/3.0/legalcode
- Changes: the model was cut after layer 8, exported to ONNX, and the weights of the
  matrix multiplies were rounded to int8. The outputs are the mean over time of
  layer 8.

This modified copy (`wavlm.onnx`) is also licensed under CC BY-SA 3.0. Microsoft does
not endorse this project.
