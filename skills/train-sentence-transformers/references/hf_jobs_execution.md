# Hugging Face Jobs Execution

Run training on Hugging Face's managed GPUs without provisioning any local infrastructure. The same training script runs locally and on Jobs. This reference covers only the Jobs-specific concerns.

## Prerequisites

- A Hugging Face account or organization with a positive [credit balance](https://huggingface.co/settings/billing). Monthly compute credits from PRO, Team, and Enterprise plans count toward the balance. See [Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing) or run `hf jobs hardware` for current rates and availability.
- `HF_TOKEN` with **write** permission. Log in once locally with `hf auth login` (from the `hf` CLI).
- Access to the `hf_jobs()` MCP tool, or the `hf` CLI (`curl -LsSf https://hf.co/cli/install.sh | bash -s`).

## The three submission paths

### 1. Inline script via MCP (recommended in Claude Code)

Pass the full training script as `script`. Dependencies come from the PEP 723 header.

```python
hf_jobs("uv", {
    "script": """
# /// script
# requires-python = ">=3.10"
# dependencies = ["sentence-transformers[train]>=5.0", "trackio"]
# ///

# <full training script content>
""",
    "flavor": "a10g-large",
    "timeout": "3h",
    "secrets": {"HF_TOKEN": "$HF_TOKEN"},
})
```

### 2. Script-from-URL via MCP

Upload the script to the Hub (as a model or dataset repo file) or a Gist, then reference by URL:

```python
hf_jobs("uv", {
    "script": "https://huggingface.co/USERNAME/scripts/resolve/main/train_bi_encoder.py",
    "flavor": "a10g-large",
    "timeout": "3h",
    "secrets": {"HF_TOKEN": "$HF_TOKEN"},
})
```

The remote MCP server cannot read local files. Pass the script inline or by URL, as shown above.

### 3. CLI

```bash
hf jobs uv run \
    --flavor a10g-small \
    --timeout 3h \
    --secrets HF_TOKEN \
    -- ./train.py
```

The CLI stages local PEP 723 scripts automatically and also accepts URLs. It streams logs by default. Pass `--detach` to return immediately instead.

Syntax gotchas:
- Command order is `hf jobs uv run`, **not** `hf jobs run uv`.
- Put Jobs flags before `--`, followed by the script path or URL and any script arguments.
- `--secrets` (plural), not `--secret`.

## Required script modifications for Jobs

Add these to your `TrainingArguments`:

```python
args = SentenceTransformerTrainingArguments(
    ...,
    push_to_hub=True,
    hub_model_id="your-username/my-model",
    hub_strategy="every_save",        # push each checkpoint; timeout-safe
    save_strategy="steps",
    save_steps=0.1,                   # every 10% of the full run, rounded up to whole steps
)
```

Why each matters:

| Argument | Why |
|---|---|
| `push_to_hub=True` | The Jobs container is destroyed after the job finishes. Without Hub push, all weights are lost. |
| `hub_model_id` | Required to identify the destination repo. |
| `hub_strategy="every_save"` | Default, but worth being deliberate about on Jobs: each checkpoint is pushed as it's written, so a timeout leaves all completed checkpoints on the Hub. `"end"` only pushes once `trainer.train()` returns, so a timeout loses everything. |
| `save_strategy="steps"` + `save_steps=0.1` | Checkpoints must actually be saved for `hub_strategy="every_save"` to push them. Fractional `0.1` = save every 10% of training, auto-scales with dataset size. |

## Secrets

Secrets are environment variables injected into the Jobs container. They never appear in logs and are not part of the script.

| Secret | Required when |
|---|---|
| `HF_TOKEN` | Always, for Hub push. Also covers Trackio auth. |
| `WANDB_API_KEY` | Using `report_to="wandb"`. |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_TOKEN` | Using MLflow with a remote server. |

The `$HF_TOKEN` syntax in the job config references the value from your local environment at submission time. The literal string `$HF_TOKEN` is replaced with your token's value. Never hardcode tokens in the script itself.

Trackio (the default tracker in this skill) uses `HF_TOKEN` for auth, so no extra secrets are needed. Only switch to the W&B / MLflow rows above if you're using those trackers.

## Timeout

Default is **30 minutes**, which is too short for almost any real training. Set explicitly:

```python
"timeout": "2h"       # 2 hours
"timeout": "90m"      # 90 minutes
"timeout": "1.5h"     # 90 minutes
"timeout": 7200       # seconds, as integer
```

Rule: **estimated training time × 1.3**. The extra buffer covers model loading, dataset caching, checkpoint saving, and Hub push.

On timeout, the container is killed immediately. Only data pushed to the Hub (`hub_strategy="every_save"` saves you here) or written to a mounted [Storage Bucket](https://huggingface.co/docs/hub/storage-buckets) survives.

## Dataset caching

By default, `load_dataset()` caches Hub downloads in `~/.cache/huggingface/hub` and processed datasets in `~/.cache/huggingface/datasets`. Both directories are **inside the job container**. When the job ends, the container is destroyed, so the next run downloads and processes the dataset again.

If your dataset is local-only, upload it once with `dataset.push_to_hub(...)`.

For large datasets, use [Jobs volumes](https://huggingface.co/docs/hub/jobs-configuration#volumes) to read files on demand or reuse both caches across runs.

- `-v hf://datasets/ORG/DATASET:/data` mounts Hub files lazily and read-only, without copying the entire dataset to ephemeral disk upfront. Access them with `load_dataset("/data", split="train")`.
- `-v hf://buckets/USERNAME/MY-BUCKET:/cache` provides persistent read-write storage across runs. Set `-e HF_HOME=/cache` to persist both [Hub and Datasets caches](https://huggingface.co/docs/datasets/cache).

## Monitoring a running job

```bash
hf jobs ps [--all]                        # running (or all) jobs
hf jobs inspect <job-id>                  # full config + status
hf jobs logs <job-id> [--follow|--tail N] # tail or stream
hf jobs cancel <job-id>
hf jobs hardware                          # list flavors + hourly rates
```

`hf jobs logs <id> --follow` under `Bash run_in_background` pairs nicely with a `Monitor` watching for the `VERDICT:` line emitted by your training script's verdict block.

MCP equivalents (signatures may vary by server version, so check the actual
tool listing): `hf_jobs("ps")`, `hf_jobs("logs", {"job_id": ...})`,
`hf_jobs("cancel", {"job_id": ...})`.

For recurring runs, `hf jobs scheduled uv run "<cron>" <script> ...`
schedules. `hf jobs scheduled ps/suspend/delete` manages.

## Common failures

### "Model not found on Hub" after a successful-looking run

The run succeeded but `push_to_hub` was not enabled. The container is gone. The weights are gone.

Fix: always set `push_to_hub=True` + `hub_model_id=...` + `secrets={"HF_TOKEN": "$HF_TOKEN"}`.

### Tracker not connecting

- **Trackio:** `HF_TOKEN` missing or lacks write permission. Add `"secrets": {"HF_TOKEN": "$HF_TOKEN"}` and make sure the token has write access.
- **W&B:** `WANDB_API_KEY` missing. Add `"secrets": {"HF_TOKEN": "$HF_TOKEN", "WANDB_API_KEY": "$WANDB_API_KEY"}`.

### OOM on first step

For a GPU OOM, reduce the per-device batch size or choose a [flavor with more VRAM per GPU](hardware_guide.md#hugging-face-jobs-flavor-guide).

### Trainer initialization fails because evaluation inputs are missing

With scheduled evaluation, the trainer raises a `ValueError` if both `evaluator` and `eval_dataset` are missing. Provide either one or both. To skip evaluation, set `eval_strategy="no"` and disable `load_best_model_at_end`.

### Dataset download times out

Increase `timeout` or [mount the dataset or a persistent cache](#dataset-caching).

### `CachedMultipleNegativesRankingLoss` + `gradient_checkpointing=True` crash

The cached losses are incompatible with gradient checkpointing. Disable `gradient_checkpointing`.

After submission, the MCP returns a job ID. Monitor with `hf_jobs("logs", {"job_id": ...})` when you want an update. Don't poll in a tight loop. End-to-end submission templates live in `scripts/train_sentence_transformer_example.py` / `scripts/train_cross_encoder_example.py` / `scripts/train_sparse_encoder_example.py`. Wrap the script contents in the inline pattern from §1 above.
