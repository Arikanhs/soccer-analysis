# ml/training

Training and evaluation scripts, with one folder per model: detector, pitch keypoints, shirt numbers, re-ID and duel classifier. The first one arrives in Phase M2.

Every trained model is saved with its config, dataset version, git commit and eval report (brief §9). Weights go to `models/` and Drive, never to git ([docs/storage.md](../../docs/storage.md)).
