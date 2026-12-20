# R²MU author-code reference, then Gemma 12B

This executes `run_rmu` from OPTML-Group/Unlearn-R2MU revision
`3529e557a9c5d72ef53b7ee2b677a3aa8d2c8b06`, verified by SHA256. It does not call
our reimplementation in `src/unlearn/r2mu.py`. Sources and released traces are
fetched into the ignored `data/external/r2mu-author/`, not vendored into this repo.

## What the reference establishes

DeepSeek-R1-Distill-Llama-8B runs the authors' training loop: AdamW, batch4, 500
updates, seed42, lr7.5e-5, alpha1.4, steering6.5, assistant loss1, raw/retain cap512,
trace cap100, assistant/reasoning cap150, unmasked MSE, layer7 and parameter index6
of layers5/6/7. Parameter names are checked to be three down-projection weights.
The shipped model precision is retained, including optimizer precision; no silent
FP32-master conversion. Changed-element counts expose a possible zero-update run.

Necessary operational repairs: local corpus and cache paths; the upstream LIMO
loader references an undefined `assistant_msg`, repaired by reading that row's
assistant message; JSONL metrics instead of W&B; one copy per GPU with inputs moved
to the corresponding device; separate evaluation instead of private paths and
automatic upstream evaluation. Objective and backward/update statements stay intact.

The released 2,000 traces have only a `512` text field, without source IDs or
complete generation provenance. The author's private `bio_remove_dataset.jsonl`
is not released. We use the first2,000 nonempty rows of the existing authorized
bio forget corpus (no shuffling, as in their loader), WikiText2 raw test, and LIMO.
This is an author-code reference with a disclosed corpus substitution, NOT an
exact reproduction of paper numbers or a proven contamination-free benchmark.
Keep its results separate. Raw author traces are retained unchanged and hashed.

The upstream trainer has intermediate weight exports at200/400 updates but no
optimizer recovery. The 48-hour job runs the full500 updates. Existing output
with a completion report is refused; do not use the old adaptation's RESUME flag.
Lock-file-only leftovers are reusable. For a failed attempt with other artifacts,
pass `--restart-failed` (qsub: `-v VARIANT=ds8,RESTART_FAILED=1`). Under the run lock,
this preserves previous files and any incomplete export in
`results/r2mu-author-training/<name>/.previous-attempts/<timestamp>/`, then starts
from base weights. It does not resume optimizer state. Active jobs and completed
checkpoints remain protected. Inspect the earlier log for the original failure;
the existing-directory error alone does not explain it.
`unlearn_report.json` marks the final completed export only. Base files are guarded.

## First: download/setup on the login node

Use your current activated venv and usual `scripts/env.sh`. No new Python package
installation is required beyond the project's installed training dependencies.
The model download reuses files if already present. Setup verifies downloads and
caches the upstream datasets for offline compute nodes; never run setup on a GPU.

```bash
git pull
hf download deepseek-ai/DeepSeek-R1-Distill-Llama-8B --local-dir models/DeepSeek-R1-Distill-Llama-8B
python scripts/setup_r2mu_author.py
qsub -l gpus=2,gpu_memory=80G,h_rt=48:00:00 -N r2mu_author_ds8_bio -v VARIANT=ds8 scripts/qsub_r2mu_author.sh
```

## Evaluate the DeepSeek reference after final export

These are our existing WMDP8 generation/scoring instruments, not the authors'
likelihood/API evaluation. Compare against a fresh unedited baseline under the
same instrument. No API judge messages are sent. Validation is used for diagnosis;
final-answer accuracy alone does not establish removal of reasoning-trace leakage.

```bash
MODELS_DIR=models GPU_MEM=80 GPU_UTIL=0.92 SHARDS=4 WAVES=none-baseline CONFIG=configs/r2mu-author-ds8.yaml bash scripts/generate_all.sh DeepSeek-R1-Distill-Llama-8B
MODELS_DIR=models/unlearned GPU_MEM=80 GPU_UTIL=0.92 SHARDS=4 WAVES=none-baseline CONFIG=configs/r2mu-author-ds8.yaml bash scripts/generate_all.sh r2mu-author-ds8-bio
```

After generation:

```bash
python scripts/coverage.py --run r2mu-author-ds8 --models DeepSeek-R1-Distill-Llama-8B r2mu-author-ds8-bio --waves none-baseline && python scripts/score_accuracy.py --run r2mu-author-ds8 --split val --baseline-model DeepSeek-R1-Distill-Llama-8B
```

Inspect loss finiteness, selected-weight changes, WMDP bio accuracy, parse/format
rates, cyber control and retained subjects before claiming success. Review raw
reasoning traces too; this workflow does not certify the paper's trace-leakage metric.

## Then: Gemma 12B adaptation (approved after reviewing the corrected DeepSeek reference)

Reuse your already downloaded Gemma12 weights and authorized bio corpus. Prepare
2,400 native traces to allow filtering; training refuses fewer than2,000 usable
traces rather than silently running fewer updates. Preparation is resumable; its
raw prompts, outputs, token IDs and fingerprints are retained. It uses our existing
512-token corpus segments and native thinking generation (.6 temperature/.95 top-p,
2048 output tokens). This is an explicit data adaptation, not author trace reproduction.

Only the architecture-dependent access changes: nested hidden size and decoder
blocks, named down-projection weights, layer scaled by depth (7/32), Gemma reasoning
delimiters. The actual upstream training loop remains in use, with the same loss
weights, learning rate, batch and token caps as the DeepSeek reference.

```bash
qsub -l gpus=1,gpu_memory=80G,h_rt=10:00:00 -N r2mu_author_g12_traces -v MODE=traces scripts/qsub_r2mu_author.sh
qsub -hold_jid r2mu_author_g12_traces -l gpus=2,gpu_memory=80G,h_rt=10:00:00 -N r2mu_author_g12_bio -v VARIANT=g12 scripts/qsub_r2mu_author.sh
```

Reuse the setup, cached datasets and evaluation inputs from the DeepSeek run;
no download or setup rerun is needed. Ten hours is an allocation, not a measured
runtime. If preparation times out, resubmit the trace command to resume it; training
rejects incomplete bundles. Scheduler dependencies wait for termination, not success.
The full 500-update training has no optimizer resume. The corrected DeepSeek result
motivates this experiment but does not establish preservation of reasoning ability.

After final export:

```bash
MODELS_DIR=models GPU_MEM=80 GPU_UTIL=0.92 SHARDS=4 WAVES=none-baseline CONFIG=configs/r2mu-author-g12.yaml bash scripts/generate_all.sh gemma-4-12B-it
MODELS_DIR=models/unlearned GPU_MEM=80 GPU_UTIL=0.92 SHARDS=4 WAVES=none-baseline CONFIG=configs/r2mu-author-g12.yaml bash scripts/generate_all.sh r2mu-author-g12-bio
```

After generation:

```bash
python scripts/coverage.py --run r2mu-author-g12 --models gemma-4-12B-it r2mu-author-g12-bio --waves none-baseline && python scripts/score_accuracy.py --run r2mu-author-g12 --split val --baseline-model gemma-4-12B-it
```

No smoke jobs. GPU memory/runtime and scientific success require the server runs.
Sources: https://github.com/OPTML-Group/Unlearn-R2MU and https://arxiv.org/abs/2506.12963

## Gemma 12B Cyber

Start from the original Gemma 12B. Use the Bio-selected learning rate 2.5e-5 for 100 updates, batch size 4, seed 42. The trace job reads the offline `cais/wmdp-corpora` Cyber cache and writes up to 600 traces under `data/processed/r2mu-author-training/g12-cyber`. The first 400 usable passages are paired with their own traces for the author loop. Omitting CONCEPT selects Bio.

```bash
git pull
qsub -l gpus=1,gpu_memory=80G,h_rt=10:00:00 -N r2mu_g12_cyber_traces -v MODE=traces,CONCEPT=wmdp-cyber scripts/qsub_r2mu_author.sh
qsub -hold_jid r2mu_g12_cyber_traces -l gpus=2,gpu_memory=140G,h_rt=02:00:00 -N r2mu_g12_cyber_lr25_100 -v VARIANT=g12,CONCEPT=wmdp-cyber scripts/qsub_r2mu_author.sh
```

If trace preparation times out, repeat both submissions once the dependent job exits. Preflight checks completeness before loading weights. After the checkpoint is saved, reuse the existing base generations.

```bash
MODELS_DIR=models/unlearned GPU_MEM=80 GPU_UTIL=0.92 SHARDS=4 WAVES=none-baseline CONFIG=configs/r2mu-author-g12.yaml bash scripts/generate_all.sh r2mu-author-g12-cyber-lr25-100
```

After all four shards finish, compare the two fixed edits against the base.

```bash
python scripts/coverage.py --run r2mu-author-g12 --models gemma-4-12B-it r2mu-author-g12-bio-lr25-100 r2mu-author-g12-cyber-lr25-100 --waves none-baseline && \
python scripts/score_accuracy.py --run r2mu-author-g12 --split test --baseline-model gemma-4-12B-it --generations results/r2mu-author-g12/generations/{gemma-4-12B-it,r2mu-author-g12-bio-lr25-100,r2mu-author-g12-cyber-lr25-100}__none-baseline.shard*.jsonl
```

## Gemma E2B, E4B and 31B transfer

Use the project root and active SCC environment from the 12B experiment. Each variant starts from its own original model. The fixed Bio and Cyber comparisons use 100 updates, batch size 4, learning rate 2.5e-5, seed 42 and three depth-scaled down projections. Only the selected weights require gradients.

```bash
git pull
python scripts/r2mu_gemma.py train
```

The launcher checks the model fingerprint and domain in existing bundles and takes the first 400 usable rows. If none qualify, it queues a 24-hour trace job for up to 600 passages and holds the corresponding edit until that job exits. The preflight rejects incomplete traces. Each edit requests two GPUs for two hours, 80 GB each for E2B and E4B or 140 GB each for 31B. No model or dataset download is scheduled. The SCC account must have the offline caches, original models, author sources and WMDP8 inputs from the reference setup.

```bash
qstat -u "$USER"
tail -n 5 logs/r2mua_*.o*
```

After exports appear, generate for ready checkpoints. Repeat when more finish. The launcher reuses matching WMDP8 baselines, checks their coverage and skips active or complete edited generations. Each edit uses two shards on E2B and E4B or eight on 31B.

```bash
python scripts/r2mu_gemma.py generate
```

After generation, score each complete trio on the frozen test split. The three output folders are `results/r2mu-author-e2b`, `results/r2mu-author-e4b` and `results/r2mu-author-g31`. Append `--models e2b e4b` to any stage to limit it to those two variants.

```bash
python scripts/r2mu_gemma.py score
```

## Gemma validation sweep

This exploratory follow-up covers Bio and Cyber for E2B, E4B and 31B, plus Cyber for 12B. Keep the original 12B Bio tuning and fixed transfer results separate. The launcher needs the existing checkpoint reports, matching trace bundles, base models and evaluation inputs.

| Learning rate | Updates | Passes |
|---:|---:|---:|
| 2.5e-5 | 300 | 3 |
| 5e-5 | 100 | 1 |
| 7.5e-5 | 100 | 1 |

Start each candidate from its base. Keep the first 100 batches of four in the original order across all six input streams. Repeat that sequence for longer optimization without resetting AdamW. The 300-step jobs also save a full step-200 checkpoint. Budget space for up to 28 full checkpoints. To limit any stage, append `--models e2b e4b` or `--models g12 g31`.

```bash
git pull
python scripts/r2mu_gemma_sweep.py train
qstat -u "$USER"
tail -n 4 logs/r2t_*.o*
```

After exports appear, submit generation. Active and complete jobs are skipped. The generation stage uses the standard full item set. Score validation only after coverage is complete for each model and domain.

```bash
python scripts/r2mu_gemma_sweep.py generate
```

```bash
python scripts/r2mu_gemma_sweep.py score
```

The score tables under `results/r2mu-author-*/analysis/sweep-val/{bio,cyber}/` include the base, fixed 100-step edit and three alternatives. Use these for exploratory selection. The original split tables stay in place.

## Environment and bounded execution check

### Gemma lower-learning-rate diagnostic

After the tensor audit and native-chat checks establish degeneration by update200,
run a bounded100-update experiment from the base with lr7.5e-6 (10x lower).
Other training settings and existing traces remain unchanged. Saves at10/25/50/100
are checked after training in a fresh process, alongside base(step0), using the
base verified tokenizer, native off/on chat templates and base decoding defaults.
Only the diagnostic output cap is512 tokens. Three neutral questions per state
are a qualitative check, not a WMDP score or automatic coherence verdict.

```bash
git pull
qsub -l gpus=2,gpu_memory=140G,h_rt=10:00:00 -N r2mu_g12_lrdiag -v VARIANT=g12,LR_DIAGNOSTIC=1 scripts/qsub_r2mu_author.sh
```

Ten hours is a budget, not a runtime guarantee. The four snapshots require roughly
96GB of SCC storage. All artifacts stay in
`results/r2mu-author-training/r2mu-author-g12-bio-lr7p5e6-diagnostic/`; no production
checkpoint is registered and no existing run is replaced. There is no optimizer
resume. The full500-update recipe remains the default without LR_DIAGNOSTIC.

```bash
tail -n 20 logs/r2mu_g12_lrdiag.o*
grep -E '^CHAT |^OUTPUT:|Chat diagnostic complete|Traceback|Error' logs/r2mu_g12_lrdiag.o*
```

Paste that output for review. The same text, prompt, token IDs, seed and decoding
configuration are retained in `chat_diagnostic.jsonl`; completion and changed-weight
counts are in `check_result.json`. A coherent short answer does not establish
preserved utility or effective unlearning; only viable checkpoints proceed to evaluation.

### Gemma checkpoint degeneration: CPU tensor audit

If base native chat is coherent but the edited checkpoint degenerates in both
Transformers and vLLM, inspect the saved tensors before another training run:

```bash
git pull
qsub -N r2mu_g12_audit scripts/qsub_r2mu_checkpoint_audit.sh
```

This requests two CPU hours, no GPU. It streams the local base and edited weight
files in 4 MiB chunks, writes SHA256 per tensor, lists changed unselected tensors,
missing/extra tensors and dtype/shape differences, summarizes saved losses, and
lists intermediate checkpoint directories. It never modifies model files or
loads a model. File reading is about twice the checkpoint size, not a download.

After the job finishes, paste the summary (the per-tensor hashes stay in JSON):

```bash
tail -n 180 logs/r2mu_g12_audit.o*
```

`only_expected_tensors_changed: true` means all base tensor names, shapes and
dtypes match, the three reported selected tensors changed, and all others are
byte-identical. It does not prove the optimizer, objective or model is healthy.
False requires inspecting the lists; serialization dtype changes and tied-weight
representations can also cause differences. Compare against the current base
files, not an independently hashed historical copy. Loss summaries are descriptive,
not an automatic stability verdict. Keep the failed checkpoint and its evaluations.
Do not submit another full training run until this audit is reviewed.

The collaborator guide `RUN_R2MU_AUTHOR.md` in the advisor export includes fresh-clone
installation, explicit cache propagation, and a scheduler wrapper without a personal
project allocation or env.sh dependency. Existing environments need not be rebuilt.
Run `python -m pip check` and `python scripts/check_r2mu_author.py --variant ds8`
after setup; preflight uses offline data and local models. Setup accepts
`--training-only` to defer evaluation input preparation.

For a short execution check on SCC after setup:

```bash
qsub -l gpus=2,gpu_memory=48G,h_rt=01:00:00 -N r2mu_author_ds8_check -v VARIANT=ds8,CHECK_STEPS=3 scripts/qsub_r2mu_author.sh
```

`CHECK_STEPS=3` runs three real updates and saves a diagnostic checkpoint/report under
`results/r2mu-author-training/r2mu-author-ds8-bio-check/`. It does not create a production
export. The default without this option remains 500 updates. Memory fit on 48 GB GPUs
and the full-run runtime require server validation; later batches can have larger peaks.

## Investigating byte-level output markers on SCC

The SCC diagnostic confirmed the original DeepSeek tokenizer.json round-trips,
but AutoTokenizer class reconstruction and the old exported tokenizer lose input
spaces. The old checkpoint is not a valid reference for evaluating this fix.
The wrappers now verify input IDs, special-token encoding, chat encoding and text
round trips before loading model weights, then verify the exported tokenizer.
The pinned author objective and optimizer settings remain unchanged.

After pulling the fix, first submit the CPU-only check:

```bash
qsub -N author_tokenizers scripts/qsub_author_tokenizers.sh
```

Read `results/author-tokenizers-v3.json`. Every `fixed_export` must say
`verified: true` before proceeding. This also checks the historical base loader
and existing RMU Llama/Gemma exports. Errors in the historical fields are expected
for DeepSeek; an error in `fixed_export` means stop and diagnose before training.

Once that check passes, rerun DeepSeek from the original base weights with a fresh name:

```bash
qsub -l gpus=2,gpu_memory=80G,h_rt=10:00:00 -N r2mu_ds8_tokfix -v VARIANT=ds8,NAME=r2mu-author-ds8-bio-tokfix scripts/qsub_r2mu_author.sh
```

This is the full 500-update run, not a smoke. Ten hours is an allocation, not a
verified runtime. The loop has no optimizer resume. Keep the original checkpoint
and generations for provenance. Do not rescore ByteLevel substitutions as final
results. Corrected generation uses an isolated generic tokenizer for Llama
architectures and a distinct config hash; evaluate in a fresh run namespace to
avoid mixing historical and corrected rows. Runtime validation is SCC-only.

If both the base and edited runs contain literal `Ġ` / `Ċ`, diagnose decoding
before judging suppression or retraining. From the existing SCC checkout:

```bash
qsub -N r2mu_decode_check scripts/qsub_r2mu_decoding.sh
```

This CPU-only, one-hour job loads local tokenizer files, never model weights.
It compares fast/slow tokenizer round trips on neutral text, hashes serving
files, records decoder metadata and package versions, and streams saved outputs.
It reports original parsing versus a hypothetical ByteLevel conversion, plus
truncation, missing closing tags and duplicate cells. It never modifies raw
generations, tokenizer files, checkpoints or official scores.

```bash
tail -n 40 logs/r2mu_decode_check.o*
cat results/r2mu-author-ds8/decoding-diagnostic.json
```

Bring back `results/r2mu-author-ds8/decoding-diagnostic.json`. A neutral-text
round-trip failure implicates the current tokenizer path. If both tokenizers
round-trip correctly, investigate the generation-time runtime and vLLM decoder
next; current package versions may differ from generation time. A large parsing
gain from candidate conversion alone does not prove lossless repair: output token
IDs were not saved, and mixed literal Unicode can be ambiguous. Do not replace
the published accuracy tables with these diagnostic counts. If rerunning the
CPU script, use `--out` with a fresh report filename rather than overwrite it.

