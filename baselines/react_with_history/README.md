# ReAct with Retrieved History

This is a separate ReAct baseline variant. The history-free ReAct implementation remains
in `baselines/react/`; this variant adds opt-only historical API annotations to each
runtime query through deterministic local retrieval.

## Components

- `history_agent.py` runs a budgeted, resumable ReAct loop. It treats history as proxy
  annotations rather than tool observations and may call only APIs from the current
  allowed shortlist.
- `history_cv.py` freezes the experiment inputs, retrieves the top three opt examples
  with local BM25, and supervises/restarts domain workers.
- `history_cv_worker.py` executes and scores isolated runs using the frozen selection.

The history pool is restricted to optimization data. Each query's retrieved context is
capped at 3,000 UTF-8 bytes, and exact-query matches are excluded. The default protocol
uses GPT-4o-mini for execution, ten repeated runs over the frozen 50-query selections,
and GPT-4o for judging.

## Run

Prepare the frozen experiment inputs:

```bash
python -m baselines.react_with_history.history_cv --prepare-only
```

Launch or inspect the default run:

```bash
python -m baselines.react_with_history.history_cv
python -m baselines.react_with_history.history_cv --status
```

For safer background recovery, use `scripts/resume_react_history_cv.py`; the coordinator
uses it for the existing user-cron recovery flow.
