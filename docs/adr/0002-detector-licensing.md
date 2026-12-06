# 0002. Detector licensing

- Status: Steps 1–2 superseded by [0007](0007-detector-choice.md): the captain chose "best performance", so the detector is picked by measurement. RF-DETR won (2026-12-06) and Ultralytics was removed, so no AGPL license is needed. Steps 3–5 still hold
- Date: 2026-12-03

## Context

The brief's default detector is Ultralytics YOLO (YOLO26, with YOLO11 as the mature fallback), which is licensed under AGPL-3.0. The brief accepted that because the project was private and non-commercial (§3 Q9, §7.10). Two things affect that today:

- The repository is now **public, with no license** (captain, 2026-12-03).
- Ultralytics reads the AGPL as requiring any project that uses its code or models, including weights trained with it, to be released under AGPL-3.0, unless the project buys an enterprise license.

Nothing in Phase 0 uses Ultralytics.

## Decision

1. Use Ultralytics for the detection and tracking baseline in Phase M2, as the brief proposes. It's the brief's default and the best-documented route to a first result.
2. **Before the commit that adds `ultralytics`, the captain picks one of these:**
   - License this repository under **AGPL-3.0**. That's one LICENSE file, and it lets others reuse the code under the AGPL's terms.
   - Use a permissively licensed detector instead, such as **RF-DETR** (Apache-2.0, but check each checkpoint's license).
3. Keep the detector behind our own interface in `saha_ml.detect`, so the rest of the pipeline never imports Ultralytics directly. Switching detectors then means changing one module and retraining.
4. Run detection offline only, on the Mac and in Colab. The website never runs a model, so the AGPL's network-use clause doesn't apply to it.
5. Check the license of every pretrained model and dataset before using it, and record it in `docs/licenses.md`.

## Revisit when

- Any commercial use is planned (§3 Q9). Then we need an Ultralytics enterprise license or a switch to RF-DETR.
- A model starts running on a server (in the website or an API).
- The repository goes private again, or gets a license.

## Consequences

- Phase M2 starts with a license decision, not just a new dependency.
- The detector interface adds a small layer of abstraction from the start.
