# SEGREGamer software submission package

This package contains the source code, frozen model artifacts, and a small real
demonstration dataset for the Fig. 4 sequence-to-phase analysis in the
SEGREGamer project. The primary model is `physics_markov_rf`, which predicts
the probability that a DNA/RNA sequence pair will form a core-shell
multiphase condensate.

## Contents

- `model_project/scripts/`: source code for feature calculation, model fitting,
  frozen-model prediction, candidate analysis, and plotting.
- `model_project/data/`: training data, the six-sequence Seg1-Seg6 demonstration
  dataset, and PMF source data.
- `model_project/artifacts/model_bundle.pkl` and `context_cnns.pt`: frozen
  artifacts required for prediction with the selected model.
- `model_project/tests/`: automated tests.
- `model_project/scripts/run_demo.py`: a command-line demo that scores all six
  Seg1-Seg6 sequences and writes a CSV result.

## System requirements

- Operating system: macOS, Linux, or Windows.
- Tested environment: macOS 27.0 with Python 3.14.6.
- Hardware: a standard CPU-only desktop or laptop is sufficient for
  installation, the demo, and frozen-model inference. No non-standard hardware
  is required. GPU hardware is optional for longer exploratory neural-network
  training runs.

All Python dependencies, including version pins for the tested environment, are
listed in `requirements.txt`.

## Installation

From the package root, create and activate an isolated Python environment, then
install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Typical installation time is 5-15 minutes on a normal desktop with an internet
connection, depending mostly on the PyTorch wheel download.

The editable installation exposes the `model_project` package, so the commands
below work without setting `PYTHONPATH`.

## Demo

The demonstration uses the real held-out Seg1-Seg6 dataset in
`model_project/data/sequences_data_fig4c.csv`.

```bash
python -m model_project.scripts.run_demo \
  --output demo_predictions.csv
```

The command writes one row per sequence with its experimental label,
`P(core-shell)`, predicted phase, physical features, context score, and
uncertainty. Expected runtime is under one minute on a normal desktop; the
frozen model is loaded once and then used for all six sequences.

## Using the predictor on new sequences

```bash
python -m model_project.scripts.predict \
  GAGAACGGAAAGTAGTAGAATAC
```

The predictor accepts a DNA or RNA sequence. RNA `U` bases are normalized to
`T` internally. Its output reports `P(core-shell)`, a binary phase call at a
0.50 threshold, the three physics features, the second-order Markov context
score, and model uncertainty.

## Candidate-panel selection

The supplied external table contains eight training-disjoint candidate
sequences. The selector normalizes DNA/RNA input, uses only the `Sequence`
column, and rejects any sequence already present in the frozen training set.

```bash
python -m model_project.scripts.select_external_sequences \
  --selection-strategy three_mechanistic_clues
```

This writes a selected panel, a screening table, and an audit report under
`model_project/outputs/`. The three-mechanistic-clues strategy is the default
and selects two disjoint endpoints for each frozen Markov-RF feature axis.

## Reproducing the analysis

The main workflow is implemented in `model_project/scripts/pipeline.py` and
`model_project/scripts/train_context.py`. The project description and command
inventory are in `model_project/base.md`.

```bash
python -m pytest model_project/tests -q
```

The full training and bootstrap workflow takes substantially longer than the
demo and is intended for a multi-core workstation:

```bash
python -m model_project.scripts.train_context \
  --repeats 5 --bootstrap 2000
```

The supplied frozen artifacts allow reviewers to run inference without
retraining. At package preparation, all 78 automated tests passed.

## Notes for reviewers

- The `outputs/**` files referenced in `model_project/base.md` and
  `model_project/physics_markov_model.md` are intermediate products produced by
  running the pipeline locally and are not shipped with this package. Everything
  needed to run the demo, the frozen predictor, and the automated tests is under
  `model_project/data/`, `model_project/viz/`, and `model_project/artifacts/`.
- The environment is pinned to the author's tested versions (Python 3.14.6, with
  exact pins in `requirements.txt`). The demo, frozen-inference, and prediction
  paths are CPU-only; a GPU is only useful for longer exploratory
  neural-network training.

## License and code availability

SEGREGamer is released under the BSD 3-Clause License; see `LICENSE` for the
full terms. The public source repository is
https://github.com/Milleroh/SEGREGamer.

The manuscript and Supplementary Information, Section 1 describe the model
inputs, evaluation design, model selection, and candidate-screening workflow.
