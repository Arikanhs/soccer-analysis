# Colab notebooks

Thin wrappers that run a single `saha` command on a Colab GPU ([ADR 0003](../../docs/adr/0003-mac-colab-workflow.md)).

Each notebook:

1. clones this repo;
2. mounts Google Drive;
3. installs with `uv sync --frozen`;
4. points `SAHA_DATA_DIR` and `SAHA_MODELS_DIR` at Drive folders;
5. runs one command.

Notebooks:

- `run_saha.ipynb`: the template.
- `train_detector.ipynb`: fine-tunes a detector (`saha detect train`, ADR 0007 round 2), with a timing run first.
- `train_ball.ipynb`: trains the multi-frame ball model (`saha ball train`, ADR 0007) on the ball clips, copied from Drive to the Colab disk first, with a timing run first.

Clear outputs before committing, because they can contain video frames. Keep secrets in Colab's Secrets panel.
