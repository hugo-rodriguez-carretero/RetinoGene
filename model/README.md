# Model folder

Put the exported model here **only on the computer that runs the app**. It is not stored in Git.

The folder made by `scripts/export_onnx.py` in the research repository contains:

| File | What it is |
|---|---|
| `model.onnx` | The 5 fold networks in one file (about 470 MB) |
| `meta.json` | Gene names, preprocessing, calibration, validation results, "other gene" settings |
| `selftest.json` | A synthetic test image (no patient data) and the probabilities the training code gives for it |
| `verify.json` | ONNX vs PyTorch on real test images |

When the app is opened by double-clicking `index.html`, browsers do not let it read this folder by itself, so
the app asks once for the folder and then keeps a copy in the browser. When the app is served by a web server,
it loads `model/` automatically.

The model is derived from the hospital's patient images: move it only by USB or a channel the hospital approves.
