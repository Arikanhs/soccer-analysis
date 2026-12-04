# 0003. Mac + Colab workflow

- Status: Accepted
- Date: 2026-12-03

## Context

Development happens on a MacBook Pro (Apple Silicon). GPU work (training and full-match processing) runs on a Google Colab subscription. Colab sessions disconnect and lose their disk. Videos, datasets and weights never go into git, and the repository is public.

## Decision

- **One CLI on both machines.** Every task is a `saha` command. The device is picked automatically (`cuda`, then `mps`, then `cpu`), and config can override it.
- **The Mac** handles development, tests, short clips, the review tools and small inference runs on MPS. Keep those runs to a few minutes.
- **Colab** handles training and full-match processing. Each task gets a thin notebook in `notebooks/colab/` that:
  1. clones the repo;
  2. mounts Google Drive;
  3. installs with `uv sync --frozen` (uv also installs Python 3.12 if the runtime has a different version);
  4. points `SAHA_DATA_DIR` and `SAHA_MODELS_DIR` at Drive;
  5. runs one `saha` command.

  Notebooks contain no pipeline logic.
- **Google Drive holds data and weights**, in dated folders (see `docs/storage.md`). The Mac reaches the same folders through Google Drive for desktop.
- **Full-match jobs are chunked and resumable.** Work is split into segments, and each segment is written to Drive as soon as it finishes. A rerun skips finished segments, so a disconnect loses at most one chunk.
- **Every pipeline stage can run alone on cached inputs** (brief §9). Iterating on events doesn't re-run detection.
- **Ask the captain before any run expected to take more than about one GPU-hour.**
- **Commit notebooks with their outputs cleared**, because outputs can contain video frames. Secrets, such as the publish token, go in Colab's Secrets panel, never in a notebook.

## Consequences

- The repository is public, so Colab can clone it without credentials.
- Every trained model is saved with its config, dataset version, git commit and eval report, so any result can be traced back to the code that made it.
