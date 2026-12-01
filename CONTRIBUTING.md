# Contributing

Create a branch for a focused change and explain its effect on measurements and outputs.
Use Python3.12 and the saved-model-compatible dependencies from `requirements.txt`.

```sh
python tools/verify_repository.py
python -m pytest -q
```

For firmware edits, compile the affected PlatformIO target. Do not flash a connected
motor automatically. Preserve canonical raw/classifier ordering and run C++ parity
when changing the model or transformation. Retrain and export together when upgrading
scikit-learn. Avoid committing binary model changes without provenance and evaluation.

Split experiments by complete run/equipment identity, never adjacent random windows.
Fit transformations on training data only; separate synthetic, measured and perturbed
inputs. Keep negative results and unavailable states. Do not call class scores physical
health or assumed trend projections measured RUL.

Do not commit environments, device credentials, API tokens, private measured logs,
external MAT archives or build outputs. Dataset changes need attribution, manifests,
hashes and a clear explanation of their evaluation role. Use the pull-request template
to record checks and practical limitations.
