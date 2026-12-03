# Colab notebooks

Thin wrappers that run a single `saha` command on a Colab GPU ([ADR 0003](../../docs/adr/0003-mac-colab-workflow.md)). The first template arrives in Phase M1.

Each notebook:

1. clones this repo;
2. mounts Google Drive;
3. installs with `uv sync --frozen`;
4. points `SAHA_DATA_DIR` and `SAHA_MODELS_DIR` at Drive folders;
5. runs one command.

Clear outputs before committing, because they can contain video frames. Keep secrets in Colab's Secrets panel.
