# Where large files live

Videos, frames, datasets and model weights never go into git. `.gitignore` blocks them, and this repo is public.

| What | On the Mac | Shared copy (and in Colab) |
|---|---|---|
| Downloaded and normalized videos, low-res proxies | `data/videos/` | Google Drive |
| Sampled frames, labels, datasets | `data/datasets/<YYYY-MM-DD>_<name>/` | Google Drive |
| Pipeline outputs per match (Parquet, checkpoints, the JSON to publish) | `data/matches/<match_id>/` | Google Drive |
| Model weights, saved with their config, dataset version, git hash and eval report | `models/<model>/<YYYY-MM-DD>_<tag>/` | Google Drive |

## Layout on disk

```
data/
  videos/<match_id>/          saha ingest
    video.mp4                 the YouTube video, copied as-is when it is already constant-frame-rate H.264
    proxy.mp4                 same frames and times at 360p, no audio
    video.json                source, format, frame count, tool versions
  matches/<match_id>/         pipeline outputs (video time)
    quality.parquet           coverage segments
    quality_samples.parquet   per-sample measures, for tuning
    quality.json              summary and the settings used
    review/coverage.mp4       colour-coded review video
  datasets/<YYYY-MM-DD>_<name>/   saha sample-frames: images/, manifest.csv, dataset.json
                              (+ prefill.json from saha detect prefill; labels/ from CVAT)
  datasets/<YYYY-MM-DD>_<name>-holdout/   --holdout: frames labeled from scratch, never trained on
models/<model>/<YYYY-MM-DD>_<tag>/
```

A match takes about 1.1–1.4 GB under `videos/` (from the three matches ingested so far), plus about 0.2 GB for its review video.

- `data/` and `models/` live in the repo folder by default. Override them with `SAHA_DATA_DIR` and `SAHA_MODELS_DIR`; in Colab, point these at the mounted Drive folder.
- Versions are dated folder names. Datasets are never overwritten: a new batch gets a new name. Add DVC only if that becomes painful.
- **Google Drive is set up when Colab is first needed (M2), not before.** M1 runs entirely on the Mac. At that point we decide whether Colab reads `video.mp4` from our private Drive folder or downloads it from YouTube itself (YouTube often blocks downloads from cloud machines). Either way the folder stays private, because it holds teammates' footage.
- Only `match.json`, `events.json`, `stats.json` and `positions.json` go to the website, one set per match.
