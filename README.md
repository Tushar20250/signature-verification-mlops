# Signature Verification — ResNet-50 + Swin-Tiny Fusion

Signature verification project using ResNet-50 and Swin-Tiny embeddings,
feature-level fusion, and 2-/6-reference CEDAR zero-shot evaluation.

## Structure

- `notebooks/` — experimentation notebook
- `src/` — reusable ML source modules
- `tests/` — lightweight automated checks
- `models/` — model-artifact documentation
- `results/` — metric/result documentation

## Current status

The notebook is the source of the current experiment. The MLOps refactor is
being built incrementally around it.

## Test

```bash
pip install -r requirements.txt
pytest -q
```
