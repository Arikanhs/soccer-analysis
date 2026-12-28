# Where large files live

Videos, frames, datasets and model weights never go into git. `.gitignore` blocks them, and this repo is public.

| What | On the Mac | Shared copy (and in Colab) |
|---|---|---|
| Downloaded and normalized videos, low-res proxies | `data/videos/` | Google Drive |
| The channel's video catalog (`saha videos catalog`: every video and its use) | `data/videos/catalog.md`, `catalog.json` | not copied (the command rebuilds it) |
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
    detect/part-<frame>.parquet   saha run-match --stage detect: detections, one file per minute
    detect/detect.json        model, settings, and which minutes are done (a stopped run resumes)
    ball_model/part-<frame>.parquet   saha run-match --stage ball-model: a ball model's dots, one file per minute
    ball_model/ball_model.json        the model, its threshold, and which minutes are done
    camera/camera.parquet     how the camera moved between frames (measured on the proxy by the
                              track stage, once; camera.json: settings), for the people tracker
    track/tracks.parquet      saha run-match --stage track: people per frame with their track id
    track/tracklets.parquet   one row per tracklet: span and role
    track/ball.parquet        the ball per frame: seen, filled in across a short gap, or in_gap (from the detector and the ball model's dots)
    track/track.json          settings and counts
    publish/*.json            saha publish: roster, match, events, stats, positions as sent to the website
    review/coverage.mp4       colour-coded review video
    review/tracks*.mp4        saha render tracks: boxes, track ids, roles, ball
  datasets/<YYYY-MM-DD>_<name>/   saha sample-frames: images/, manifest.csv, dataset.json
                              (+ prefill.json from saha detect prefill; labels/ from CVAT:
                              each export with a .jobs.json of its CVAT jobs' states)
  datasets/<YYYY-MM-DD>_<name>-holdout/   --holdout: frames labeled from scratch, never trained on
  datasets/<YYYY-MM-DD>_<name>/   saha ball sample-clips: every frame of short clips (kind ball-clips);
                              labels/ holds the CVAT video export and frames.json
  reports/detect/             saha detect bakeoff
  reports/ball/eval_<time>.json   saha ball eval: ball finders scored on the held-out clips
  reports/eval/<match>_<time>/    saha eval: report.md, results.json and overlays/ of the
                              pipeline's detector on every golden frame
models/<model>/<YYYY-MM-DD>_<tag>/   saha detect train, saha ball train: weights and train.json
```

A match takes about 1.1–1.4 GB under `videos/` (from the three matches ingested so far), plus about 0.2 GB for its review video.

- `data/` and `models/` live in the repo folder by default. Override them with `SAHA_DATA_DIR` and `SAHA_MODELS_DIR`; in Colab, point these at the mounted Drive folder.
- Versions are dated folder names. Datasets are never overwritten: a new batch gets a new name. Add DVC only if that becomes painful.
- **Google Drive (set up 2026-12-05):** a private `My Drive/soccer-analysis/` folder holds `data/` and `models/` in the same layout. It's copied there with Google Drive for desktop. Colab reads `video.mp4` from it rather than downloading from YouTube, which often blocks cloud machines. The folder stays private, because it holds teammates' footage.
- Only `match.json`, `events.json`, `stats.json` and `positions.json` go to the website, one set per match.
