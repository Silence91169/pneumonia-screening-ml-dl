# Metric provenance

Last reviewed: 12 December 2026.

| Artifact | Provenance | Scientific status |
|---|---|---|
| `classical_training.json` | Produced by `scripts/train_classical.py` from the full training and validation feature caches. Records five-fold CV selection, validation scores, fitting times, split use, and artifact paths. | **Verified training record.** Not held-out test evidence. |
| `model_comparison.json` / `.csv` | Produced by `scripts/evaluate.py` from three calibrated SVM artifacts and 624-row held-out feature caches. The evaluator fails closed when required artifacts are absent and records model/cache SHA-256 hashes. | **Reported held-out evidence with unresolved binary provenance.** The committed models do not match the recorded evaluation hashes, and the feature caches are absent. |
| `resnet18_test_metrics.json` | Produced by `scripts/evaluate_cnn.py` from a checkpoint and the 624 test rows in `split_manifest.csv`. Its 624 unique sample paths match the tracked manifest in exact order. | **Internally consistent reported held-out evidence.** The result does not record a checkpoint hash, so it cannot be tied cryptographically to the committed checkpoint. |
| `resnet18_best.history.json` | Training history written alongside the selected checkpoint by `scripts/train_cnn.py`. The checkpoint records the selected epoch and validation loss. | **Verified training history.** |

## Historical context

An earlier implementation could generate a synthetic 120-sample comparison when real feature artifacts were absent. That fallback was removed, and the current `model_comparison` artifacts replaced it with real 624-image evaluation output. The current evaluator refuses to write results unless all required trained models and real held-out feature caches exist.

The former `test_benchmark_metrics.json` also described 120 samples but had no generating script, sample identifiers, artifact hashes, or run configuration. It was unverified and was removed from the final repository; it must not be used as research evidence.

## Evaluation policy and limitations

`PNEUMONIA` is encoded as the positive class (`1`) and `NORMAL` as the negative class (`0`). The test split is reserved for final evaluation and is not used for fitting, hyperparameter selection, calibration, or checkpoint selection.

The classical feature caches store labels but not sample identifiers. Their 624 labels and ordering agree across the HOG and combined caches and follow the test-manifest workflow, but identifier-level equality cannot be independently reconstructed from those caches alone. The ResNet18 result records all evaluated test paths.

## 12 December 2026 integrity review

The SHA-256 values embedded in `model_comparison.json` do not match any committed version of the corresponding model files:

| Model | Evaluation-recorded SHA-256 | Current committed SHA-256 |
|---|---|---|
| `hog_linear_svm` | `3fa59469ef6e9bf5323baa7388384e5f883b3731a8bb9a4d43d39bd9d76bde8b` | `b57af794efe5d1fd3248c1ff03ee73ceae64818ac569c59fbced221cd6788d28` |
| `hog_rbf_svm` | `4fd686f9c0ffeafcea1544a1a404990236be8d023c7b1d177539b3aecf8aa1a2` | `f42977965e5d79b0aa809ca6541898079668b2f7e577898aa763546c9c7c1757` |
| `hog_lbp_rbf_svm` | `872e930a1ba3e4bcdf0de2a1d36f98a22dd5e49a7367e7f72137c62d092ec9e4` | `bdc412615291b70b8d437d7b2181fcf03c021b7708d0fea8168cbf12e9ea859d` |

The results remain useful as reported historical artifacts, but they must not be presented as independently reproduced performance of the current binaries. Resolving this requires either the exact evaluated binaries and feature caches or a fresh evaluation from the source dataset. `results/models/CHECKSUMS.sha256` serves a different purpose: it protects the currently deployed serialized files from tampering before deserialization and does not assert metric provenance.
