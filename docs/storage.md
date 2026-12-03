# Where large files live

Videos, frames, datasets and model weights never go into git. `.gitignore` blocks them, and this repo is public.

| What | On the Mac | Shared copy (and in Colab) |
|---|---|---|
| Downloaded and normalized videos, low-res proxies | `data/videos/` | Google Drive |
| Sampled frames, labels, datasets | `data/datasets/<YYYY-MM-DD>_<name>/` | Google Drive |
| Pipeline outputs per match (Parquet, checkpoints, the JSON to publish) | `data/matches/<match_id>/` | Google Drive |
| Model weights, saved with their config, dataset version, git hash and eval report | `models/<model>/<YYYY-MM-DD>_<tag>/` | Google Drive |

- `data/` and `models/` live in the repo folder by default. Override them with `SAHA_DATA_DIR` and `SAHA_MODELS_DIR`; in Colab, point these at the mounted Drive folder.
- Versions are dated folder names. Add DVC only if that becomes painful.
- The Drive folder is set up in Phase M1. It holds teammates' footage and data, so keep it private.
- Only `match.json`, `events.json`, `stats.json` and `positions.json` go to the website, one set per match.
