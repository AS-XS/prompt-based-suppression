# R²MU author runner: collaborator audit, 2026-11-19

## What the supplied error establishes

The log at checkout `29f0f17` stopped at the old existing-run guard, before training.
It does not explain the original failed attempt or demonstrate a CUDA/environment
failure. The newer runner supports explicit `--restart-failed` / `RESTART_FAILED=1`:
it archives previous artifacts and restarts from base weights. It does not resume
optimizer state. Concurrent runs and completed production checkpoints remain protected.

## Environment and setup changes

- The advisor SCC wrapper no longer assumes the researcher's project allocation,
  personal `env.sh`, or a silently selected CUDA module. Supply your allocation with
  `qsub -P`; use `.venv`, `venv`, or `VENV_DIR`. `CUDA_MODULE` is optional and explicit.
- The guide documents identical cache variables for online setup and offline jobs.
  A fresh login shell must restore those variables before submission.
- Setup checks missing evaluation inputs before downloading. `--training-only`
  permits a training check without building evaluation inputs; generation still
  requires frozen WMDP8 items and a split.
- `scripts/check_r2mu_author.py` prints interpreter/package versions, resolves the
  effective HF caches, validates pinned source hashes, offline WikiText/LIMO data,
  bio text count, model shard presence, and local tokenizer/chat template loading.
  `--gpu` additionally requires two CUDA devices and tests bf16 matrix operations.
- The guide runs `python -m pip check`. Published vLLM 0.24.0 metadata requires
  torch 2.11.0 and Transformers >=5.5.3; the repository pins Transformers 5.13.0.
  Do not independently upgrade torch in this shared environment.

## Bounded GPU diagnostic

`CHECK_STEPS=3` invokes the actual author loop for three updates at unchanged batch,
precision, loss and optimizer settings. It appends `-check` to the run name, saves
its checkpoint and `check_result.json` under the training work directory, and exits
normally. The report includes changed-parameter counts and peak allocated/reserved
memory per GPU. Non-finite metrics or unchanged selected weights fail the check.
No production checkpoint/report is exported. Default full training remains 500 updates.
The upstream loop needs at least two steps to save a checkpoint; the diagnostic CLI
therefore accepts only 2–10 steps.

## Validation and limits

Run future validation on SCC, not the researcher's laptop. The checks described
below were performed before that constraint was stated. Publication of this update
does not run the local export test suite; SCC validation remains required.

Tests exercise restart archival and active-lock protection, missing model shards,
missing evaluation files, training-only setup, advisor shell execution without
personal files, and diagnostic argument forwarding. Real pinned author-source tests
exercise autograd and a small Transformers Llama model, check that only the three
selected down projections change, and verify the frozen reference remains unchanged.
An end-to-end diagnostic test uses the real loop and a tiny Llama, with model/data
construction and CUDA reporting replaced by CPU fixtures; it checks diagnostic output
and absence of a production export.

The CPU framework validation uses Python 3.12, torch 2.11.0, and Transformers 5.13.0.
It is not a Linux/CUDA/vLLM installation test. CUDA drivers, SCC allocation/module
availability, gated dataset permissions, the collaborator's actual caches, full 8B/12B
memory fit and scientific effectiveness require server evidence. Preflight does not
load full model weights; the three-step check measures only the batches it runs.
Later batches may have larger memory peaks. The current loop holds multiple forward
graphs; one model occupies each GPU, so two 48 GB GPUs do not form a pooled 96 GB device.
No claim of 48 GB fit follows from parameter-size estimates alone.

Use [RUN_R2MU_AUTHOR.md](RUN_R2MU_AUTHOR.md) for the fresh-clone and submission commands.
