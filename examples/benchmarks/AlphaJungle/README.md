# AlphaJungle Reproduction

This directory contains a staged reproduction scaffold for "Navigating the Alpha Jungle: An LLM-Powered MCTS Framework for Formulaic Factor Mining".

## What Is Implemented

- Formula DSL execution for paper-style operators such as `Ma`, `Pct`, `Zscore`, `Corr`, `Skew`, `Autocorr`, `Greater`, and `Less`.
- Multi-dimensional alpha scoring with effectiveness, stability, turnover, diversity, and overfitting-risk dimensions.
- An `AlphaZoo` repository with JSONL/CSV persistence.
- LLM generation adapters:
  - `heuristic`: offline deterministic generator for smoke tests.
  - `openai`: optional OpenAI-backed generator with heuristic fallback.
- MCTS search with UCT-style selection, weak-dimension refinement, backpropagation, and dynamic budget growth.
- Frequent Subtree Avoidance (FSA) with abstracted formula fragments.
- Qlib-native baseline runner for Alpha158/Alpha360.
- Paper matrix runner for CSI300/CSI1000 and 10/30-day horizons.

## Minimal Search

```bash
python examples/benchmarks/AlphaJungle/workflow.py \
  --provider-uri ~/.qlib/qlib_data/cn_data \
  --market csi300 \
  --benchmark SH000300 \
  --horizon 10 \
  --max-generations 100
```

This runs the alpha generation loop and writes:

- `output/evaluations_<market>_<horizon>d.csv`
- `output/zoo_<market>_<horizon>d.csv`
- `output/zoo_<market>_<horizon>d.jsonl`
- `output/prompt_log.jsonl`

## Train Final Models

Add `--train-models` after the search can produce enough effective alphas:

```bash
python examples/benchmarks/AlphaJungle/workflow.py \
  --provider-uri ~/.qlib/qlib_data/cn_data \
  --market csi300 \
  --benchmark SH000300 \
  --horizon 10 \
  --max-generations 1000 \
  --train-models \
  --alpha-counts 10 50 100
```

The workflow trains LightGBM and the paper-style three-layer MLP, then records IC/RankIC through `SigAnaRecord` and portfolio metrics through `PortAnaRecord`.

## Native Baselines

```bash
python examples/benchmarks/AlphaJungle/native_baseline.py \
  --provider-uri ~/.qlib/qlib_data/cn_data \
  --market csi300 \
  --benchmark SH000300 \
  --horizon 10
```

This runs Alpha158/Alpha360 with LightGBM and MLP using the same date split and top-k/drop-n settings.

## Paper Matrix

Use `--dry-run` first to inspect commands:

```bash
python examples/benchmarks/AlphaJungle/run_paper_matrix.py \
  --provider-uri ~/.qlib/qlib_data/cn_data \
  --include-baselines \
  --train-models \
  --max-generations 3000 \
  --dry-run
```

Then remove `--dry-run` for the full run.

## OpenAI Generation

Set `OPENAI_API_KEY` and pass `--llm openai`:

```bash
OPENAI_API_KEY=... python examples/benchmarks/AlphaJungle/workflow.py \
  --provider-uri ~/.qlib/qlib_data/cn_data \
  --llm openai \
  --llm-model gpt-4.1 \
  --max-generations 1000
```

The prompt and response log is saved to `prompt_log.jsonl` for reproducibility.

## Notes

- The default `heuristic` generator is meant to validate the pipeline without API cost. It is not expected to match the paper's LLM generation quality.
- Exact paper numbers depend on the same data version, universe definitions, transaction assumptions, and LLM responses.
- The default label is a close-to-close future return: `Ref($close, -horizon) / $close - 1`.
- The full paper-scale run can be expensive. Start with 100-300 generations before scaling to 1000/2000/3000.
