# Model folder

Put the exported model here **only on the computer that runs the app**. It is not stored in Git.

The folder made by `scripts/export_onnx.py` in the research repository contains:

| File | What it is |
|---|---|
| `model.onnx` | The 5 fold networks in one file (about 470 MB) |
| `meta.json` | Gene names, preprocessing, calibration, validation results, "other gene" settings |
| `selftest.json` | A synthetic test image (no patient data) and the probabilities the training code gives for it |
| `verify.json` | ONNX vs PyTorch on real test images |

A **combined model** (made by `scripts/combine_exports.py`, e.g. Model 1 + D) has `model_1.onnx`, `model_2.onnx`, …
instead of `model.onnx`; `meta.json` lists them under `components` with their weights and preprocessing. The app
runs each part on the image the way that part was trained (size, proportions), averages the probabilities with
the weights, applies one temperature, and averages the maps on the image.

The combined folder also lists **variants** in `meta.json`: the combination and each part used alone (e.g. "Model 1 + D",
"Model 1", "D"), with their own test tables and self-test values. All parts are loaded once, so the selector next to
the model name (or the Model page) switches between them instantly. Each result records which model made it, and
History and Performance can be filtered by model.

When the app is opened by double-clicking `index.html`, browsers do not let it read this folder by itself, so
the app asks once for the folder and then keeps a copy in the browser. When the app is served by a web server,
it loads `model/` automatically.

The model is derived from the hospital's patient images: move it only by USB or a channel the hospital approves.
