# RetinoGene (research prototype)

Designed and developed by Hugo Rodríguez Carretero ([ORCID 0009-0009-6914-9181](https://orcid.org/0009-0009-6914-9181)).

A browser app that suggests the most likely of 22 retinitis pigmentosa genes from one fundus autofluorescence
(FAF) image, shows the five most likely genes with their probabilities, refers low-confidence cases for
genetic testing, and shows where in the image the model found its evidence.

It runs **entirely on the user's computer**: no installation, no internet, no server. Images never leave the
computer. Works in Chrome, Edge and Safari on Windows and macOS.

> Research use only. Not a medical device. Genetic testing remains the reference.

## Using it

The trained models are **not included**: they are derived from patient images and stay with the study's
hospitals under their data terms. The research code that trains and exports them is in
[rp-genotype-faf](https://github.com/hugo-rodriguez-carretero/rp-genotype-faf).

1. Copy this folder and the model folder to the computer.
2. Double-click `index.html`.
3. The first time, choose the model folder (`meta.json`, `selftest.json` and `model.onnx`, or `model_1.onnx`,
   `model_2.onnx`… for a combined model). With "Keep the model
   on this computer" ticked, it opens automatically afterwards.
4. Drop FAF images (JPEG or PNG; TIFF only in Safari) on the Analyse page.

## What it shows

- **Analyse**: top suggestion or "refer for genetic testing" at the chosen confidence level (all, 30, 50, 70,
  90%); the top 5 genes; the evidence map for any of them; automatic notes (close calls, syndromic genes,
  square images that look like Heidelberg, low resolution); the clinician's review (right or wrong, true gene,
  notes) and a case reference.
- **History**: every analysis on this computer, with search and filters, CSV export, and backup and restore.
  Results are saved the moment they are computed, so nothing is lost when moving between pages.
- **Performance**: accuracy on the reviewed cases, per confidence level and per gene, next to the validation
  results.
- **Model**: model details, the start-up self-check, speed, and what to expect from validation.

## How it works

- `js/preprocess.js` reproduces the training preprocessing exactly: Pillow's bilinear resize (8-bit fixed
  point), the pad-to-square step and the ImageNet normalisation. Tested pixel-identical to Pillow.
- The model runs with [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.17.3: on the graphics card
  through WebGPU when available (fast), otherwise on the processor through WebAssembly (slower). The runtime
  is in `vendor/` (MIT licence); its WebAssembly file is embedded as base64 so the app works from a local folder.
- On every start the app runs a built-in synthetic test image and compares the probabilities with those the
  training code gave for it (`selftest.json`). The Model page shows the result.
- No temperature scaling (T = 1, `meta.json`, `temperature`): a temperature fitted on the validation folds cannot
  see the full ensemble (each validation image is scored only by the networks that did not train on it) and made
  it underconfident on test (ECE 0.065 -> 0.140 for Model 1 + D). Each confidence level shows its test results.
- A combined model runs every part with its own preprocessing, takes the weighted mean of their probabilities,
  then applies one temperature to it; the maps are the weighted mean of the parts' maps, placed on the image.
- Maps are LayerCAM on the network's last convolutional layer, computed inside the model file for all 22 genes.
- "Other gene" detection: the model also returns how similar the image is to each gene's training images. The
  score is stored with every result but stays switched off (`meta.json`, `other_gene.enabled`) until it has been
  validated on images of genes outside the 22. Enabling it later needs only `meta.json`, not a new app.
- History is stored in the browser (IndexedDB). Clearing browser data deletes it: use **Back up** regularly.

## Making the model

In the research repository (`rp-genotype-faf`), on Deucalion:

```
sbatch --export=ALL,RUN=<run name>,ARGS="--camera optos --keep_aspect --input_size 448" slurm/export.sbatch
```

This writes `exports/<run name>/` with the four model files.

## Citation

If you use RetinoGene in your research, please cite:

Rodríguez Carretero H, Machado J, Marta A, Pires D, Marques JP, Cunha A. RetinoGene: Gene Prediction for
Retinitis Pigmentosa Using Fundus Autofluorescence Images With Confidence-Based Referral. Zenodo. 2026.
[doi:10.5281/zenodo.25066980](https://doi.org/10.5281/zenodo.25066980)

## License

Copyright (c) 2026 Hugo Rodríguez Carretero.

Free for non-commercial research use under the [PolyForm Noncommercial License 1.0.0](LICENSE). Any commercial
use requires the author's written permission. ONNX Runtime Web in `vendor/` is under its own MIT license
(`vendor/LICENSE-onnxruntime.txt`).

Research use only. Not a medical device: genetic testing remains the reference. Provided as is, without warranty.
