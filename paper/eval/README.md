# Practice-question evaluation for the technical report

Everything needed to recompute the practice-question numbers in the report: outcomes with their
sources, three fresh runs of the submitted agent with every model call, and the analysis scripts.

## Contents

| Path | What it is |
|---|---|
| `outcomes/<unit>.json` | First published value or label per entity, with source URL and retrieval date (Treasury, CFTC, ALFRED, SEC, Nasdaq). |
| `runs/run{1,2,3}/<unit>/` | One fresh run per folder: `answer.json` (submitted answer), `call-NN.json` (every model call with prompt size, temperature and raw reply), `log.txt`. |
| `runs/run{1,2,3}.log` | Per-unit status, request count and wall time. |
| `evaluate.py` | Scores answers against outcomes and our reimplementation of each question's naive rule. Writes `eval.json`. |
| `ablation.py` | Re-parses every logged reply with the agent's parser and compares one answer, pooled answers and widened pooled answers. Writes `ablation.json`. |
| `analysis.py` | Calibration (coverage with Wilson intervals, interval-score ratios, leave-one-question-out choice of the widening factor) and the sample-count curve. Writes `../data/practice.json`, which the figure scripts read. |
| `quote_audit.py`, `quote_audit_sample.json` | Redraws the 30-quote sample from run 1 and prints the rating counts. Each rating has a one-line reason. |

## Reproduce

From the repository root, with the agent's environment:

```sh
cd paper/eval
python evaluate.py runs/run1 runs/run2 runs/run3 --json eval.json
python ablation.py runs/run1 runs/run2 runs/run3
python analysis.py runs/run1 runs/run2 runs/run3
python quote_audit.py
```

To produce new runs, put `OPENROUTER_API_KEY` in the repository's git-ignored `.env` and run
`python -m baselines.vector_agent.tests.run_local --parallel 5 --out paper/eval/runs/runN`.

## Provenance and limits

- Runs: source commit `42cce92`; the agent code is identical to the submitted container
  `vector-rc23-629bc4c` (commit `629bc4c`). Model: `nvidia/nemotron-3-super-120b-a12b` through
  OpenRouter, a third-party copy of the organizers' model, so scores can differ from official ones.
- Runs were made on 6 December 2026, after the competition ended. The outcomes were collected on
  7 October 2026 and were used then to choose the widening factor and two label rules
  (`../../docs/experiment-lineage.md`). All practice-question results are therefore in-sample.
- Naive references in `evaluate.py` are our reimplementation. For credit events and macro
  revisions they differ from the organizers' naive rule; the report uses the organizers' values.
- Quote ratings were made by an LLM (Claude), each with a one-line reason; they are not hand-checked.
