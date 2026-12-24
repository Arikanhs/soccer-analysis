# Licenses

Before using any dependency, pretrained model or dataset, check its license and add a row here.

## This repository

Public on GitHub with **no license** (decided 2026-12-03). The code is visible, but all rights are reserved. Adding a license later takes one file; AGPL-3.0 would match Ultralytics (ADR 0002).

## Dependencies (Phase 0)

Licenses are taken from the installed package metadata.

| Package | Version | License | Used for |
|---|---|---|---|
| pydantic | 2.14 | MIT | Data contract, config validation |
| PyYAML | 6.0 | MIT | YAML configs |
| typer | 0.29 | MIT | The `saha` CLI |
| hatchling | 1.33 | MIT | Python build backend |
| pytest, ruff, jsonschema (dev) | 9.2, 0.17, 4.26 | MIT | Tests, lint, checking fixtures against the JSON Schema |
| zod | 4.6 | MIT | Validating contract files at runtime (web, later mobile) |
| typescript (dev) | 6.0 | Apache-2.0 | Types. Pinned to 6.0 because typescript-eslint doesn't support 7.x yet |
| vitest, eslint, @eslint/js, typescript-eslint, prettier, @types/node (dev) | 5.1, 10.16, 10.0, 8.74, 3.10, 24.19 | MIT | Tests, lint, formatting |
| postgres:17-alpine (Docker image) | 17 | PostgreSQL License | Local development database |

## Dependencies (Phase M1)

| Package | Version | License | Used for |
|---|---|---|---|
| scipy | 1.18 | BSD-3-Clause | Least squares for the camera fit (M3). It was already installed through trackers and supervision |
| yt-dlp | 2026.11 | Unlicense | Downloading match videos. Installed **without** its `[default]` extra, which pulls in `mutagen` (GPL-2.0) that we don't need |
| yt-dlp-ejs | 0.8 | Unlicense AND MIT AND ISC | Lets yt-dlp solve YouTube's JavaScript challenges (runs on Node or Deno) |
| opencv-python-headless | 5.1 | Apache-2.0 (the wheel bundles FFmpeg libraries under LGPL) | Decoding video, image measures, drawing the review video |
| numpy | 2.5 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib) | Frame arrays |
| pyarrow | 26.0 | Apache-2.0 | Internal Parquet files |
| FFmpeg (Homebrew, not a Python package) | 8.0.1 | GPL-3.0-or-later as built by Homebrew | Copying, re-encoding and probing video. Run as a separate program, never linked or shipped |
| cvat-sdk | 2.84.0 (pinned to the server) | MIT | Creating labeling projects and tasks in our CVAT |
| attrs, platformdirs (via cvat-sdk) | 26.1, 4.14 | MIT | |
| pillow (via cvat-sdk) | 13.0 | MIT-CMU | |
| packaging (via cvat-sdk) | 26.4 | Apache-2.0 OR BSD-2-Clause | |
| tqdm (via cvat-sdk) | 4.70 | MPL-2.0 AND MIT | Used unmodified |
| CVAT (Docker images, `~/cvat`) | 2.84.0 | MIT | The labeling server. Run in Docker, not linked |

## Dependencies (Phase W1)

The website in `apps/web`, except for the two ESLint plugins, which are root devDependencies.

| Package | Version | License | Used for |
|---|---|---|---|
| next | 16.5 | MIT | The web framework: pages and the REST API |
| react, react-dom | 19.3 | MIT | UI |
| next-intl | 4.16 | MIT | Turkish and English text, number and date formats |
| drizzle-orm | 0.45 | Apache-2.0 | Database queries and schema |
| drizzle-kit (dev) | 0.31 | MIT | Generating SQL migrations from the schema |
| postgres (postgres.js) | 4.2 | Unlicense | Postgres driver |
| @electric-sql/pglite (dev) | 0.6 | Apache-2.0 | In-memory Postgres for the tests |
| tailwindcss, @tailwindcss/postcss | 4.3 | MIT | Styling |
| shadcn (dev) | 4.24 | MIT | Copies UI components (button, card, table, badge) into `src/components/ui` |
| cn | 0.5 | MIT | Merging Tailwind class names (by the shadcn author) |
| class-variance-authority | 0.7 | Apache-2.0 | Component style variants |
| radix-ui | 1.8 | MIT | Accessible UI primitives under the shadcn components |
| lucide-react | 1.87 | ISC | Icons |
| tw-animate-css | 1.4 | MIT | Animations used by the shadcn components |
| sharp (optional dependency of next) | 0.35 | Apache-2.0 | Next.js image optimization |
| @img/sharp-libvips-* (via sharp) | 1.3 | LGPL-3.0-or-later | Image library inside sharp. Prebuilt, dynamically linked and unmodified; runs only on the server |
| Geist font (via `next/font/google`) | — | OFL-1.1 | Site font. Downloaded at build time and served from our own site, so visitors make no requests to Google |
| @playwright/test (dev) | 1.65 | Apache-2.0 | Browser tests at desktop and phone width |
| Chromium for Playwright (downloaded to `~/Library/Caches/ms-playwright`) | 1255 | BSD-3-Clause and others (Chromium) | Browser the tests run in. Not part of the site |
| tsx (dev) | 4.23 | MIT | Running the migrate and seed scripts |
| @types/react, @types/react-dom (dev) | 19.3 | MIT | Types |
| @next/eslint-plugin-next, eslint-plugin-react-hooks (dev) | 16.5, 7.1 | MIT | Lint rules for Next.js and React |

## Dependencies (Phase M2, the detector)

RF-DETR won the detector comparison (ADR 0007, 2026-12-06), so `rfdetr` and what it pulls in are main dependencies of `ml/pyproject.toml`. Its training extras are in the `train` group (`uv sync --group train`).

**Removed on 2026-12-06:** `ultralytics` 8.4 (AGPL-3.0-or-later), with `ultralytics-thop` and `ultralytics-platform` (AGPL-3.0). They were used only to compare YOLO26 in rounds 1 and 2; analytics and runtime installs were switched off while they were installed. With them gone, the repository needs no AGPL license.

| Package | Version | License | Used for |
|---|---|---|---|
| rfdetr | 1.12 | Apache-2.0 | RF-DETR Nano to Large. The XL, 2XL and smaller "plus" models are excluded: `rfdetr-plus` is under PML-1.0, which requires a Roboflow platform plan and allows built-in usage tracking |
| torch, torchvision | 2.15, 0.29 | BSD-style (torch: Apache-2.0, BSD, MIT and others) | Running the models; Apple's GPU (MPS) on the Mac, CUDA in Colab |
| transformers, tokenizers, safetensors, huggingface-hub, hf-xet, kernels (via rfdetr; transformers also directly since M4) | 5.26, 0.23, 0.8, 2.5, 1.8, 0.19 | Apache-2.0 | RF-DETR's backbone and weight loading; the appearance embedders of the identity stages (M4) |
| timm (M4, 2026-12-24) | 1.0 | Apache-2.0 | The vision transformer inside PARSeq, the shirt-number reader (`saha_ml/numbers/`) |
| supervision (via rfdetr) | 0.32 | MIT | RF-DETR's detection results |
| av (via rfdetr) | 19.0 | BSD-3-Clause; the wheel bundles FFmpeg libraries | Video reading inside rfdetr (we decode with OpenCV) |
| nvidia-* and cuda-* packages, triton (via torch, Linux only) | — | NVIDIA's own licenses; triton MIT | GPU runtime in Colab. Not installed on the Mac |
| Everything else it pulls in (matplotlib, scipy, polars, sympy, networkx, httpx, requests, jinja2, psutil and others; see `ml/uv.lock`) | — | MIT, BSD, Apache-2.0, PSF, or MPL-2.0 (certifi) | |

Tracking (`saha run-match <id> --stage track`):

| Package | Version | License | Used for |
|---|---|---|---|
| trackers | 2.7.0 | Apache-2.0 | ByteTrack, linking each frame's people into tracklets (by Roboflow, the RF-DETR authors). Pinned: 2.7.1 needs a `pydeprecate` that rfdetr 1.12 refuses. It asks for the GUI build of OpenCV, which `ml/pyproject.toml` overrides with the headless build we already use |
| jsonargparse (via trackers) | 4.53 | MIT | Command-line parsing inside trackers; we don't use its CLI |

Fine-tuning (`saha detect train`, the `train` group) needs RF-DETR's training code, the `rfdetr[train]` extra:

| Package | Version | License | Used for |
|---|---|---|---|
| pytorch-lightning, lightning-utilities, torchmetrics | 2.6, 0.15, 1.8 | Apache-2.0 | RF-DETR's training loop |
| accelerate, peft | 1.16, 0.22 | Apache-2.0 | Imported by RF-DETR's training code |
| faster-coco-eval, torch-hungarian | 1.8, 0.1 | Apache-2.0 | Scoring during training; box matching in the loss |
| pycocotools, ultrafast-pycocotools | 2.0, 0.1 | FreeBSD (BSD-2-Clause), BSD-2-Clause | COCO scoring during training |
| hotcoco, vernier | 1.2, 0.6 | MIT; MIT OR Apache-2.0 | COCO scoring during training |
| roboflow | 1.7 | Apache-2.0 | Client for Roboflow's platform. RF-DETR imports it only in a model-upload function, which we don't call |
| simplejpeg, pillow-avif-plugin, filetype | 1.10, 1.6, 1.2 | MIT | Image reading during training |
| aiohttp and its helpers (aiosignal, aiohappyeyeballs, frozenlist, multidict, propcache, yarl), requests-toolbelt, python-dotenv, six | — | Apache-2.0, MIT, PSF-2.0 (aiohappyeyeballs), BSD-3-Clause (python-dotenv) | Pulled in by the packages above |

Weights are downloaded to `models/pretrained/` (gitignored): RF-DETR from Roboflow's file server (Apache-2.0), and, for the comparison only, YOLO26 from Ultralytics' GitHub releases (AGPL-3.0). Both are COCO-trained. Our fine-tuned weights are in `models/<run>/`, never in git.

## Planned, with license implications

| Component | License | Note |
|---|---|---|
| Ultralytics YOLO (YOLO26) | AGPL-3.0 | Not used: RF-DETR won the comparison and Ultralytics was removed (ADR 0007). Adding it back would mean an AGPL-3.0 LICENSE for this repository (ADR 0002) |

## Pretrained models and datasets

| Model | Source | License | Used for |
|---|---|---|---|
| YOLO26 m, l, x (COCO) | github.com/ultralytics/assets releases, v8.4.0 | AGPL-3.0 | Detector comparison, rounds 1 and 2 only (ADR 0007). No longer used |
| RF-DETR Medium, Large (COCO) | repo.roboflow.com/rfdetr | Apache-2.0 | Detector comparison; RF-DETR Large is the starting point of our fine-tuned detector (ADR 0007) |
| WASB soccer weights (`wasb_soccer_best.pth.tar`) | Google Drive link in github.com/nttcom/WASB-SBDT (code MIT, pinned commit `923462c`, cloned into `models/third_party/`, not into git) | Not stated for the weights | Ball model comparison (ADR 0007), and the starting point for our own ball model (`init: wasb-soccer` in `configs/ball.yaml`, captain's choice, 2026-12-09). These weights and every model trained from them stay private (Drive, never in git); publishing a ball model would mean training from scratch or asking the authors. Loaded with `weights_only=True`, checked by SHA-256 |
| DINOv2 small and base (`facebook/dinov2-small`, `facebook/dinov2-base`) | huggingface.co, cached in `models/pretrained/huggingface/` | Apache-2.0 (code and weights; the model card's license) | Appearance embedders compared for re-identification (`saha identity bakeoff`, `configs/identity.yaml`, Phase M4) |
| SigLIP base (`google/siglip-base-patch16-224`) | huggingface.co, cached in `models/pretrained/huggingface/` | Apache-2.0 (the model card's license) | Appearance embedder for re-identification (Phase M4); only its vision tower is used |
| PARSeq base (`parseq-bb5792a6.pt`) and its model code | github.com/baudm/parseq: weights from release v1.0.0, downloaded into `models/parseq/` and checked by the hash in the file name; the model code copied at commit `1902db0` into `ml/saha_ml/numbers/parseq/` with its LICENSE and NOTICE (inference only, changes listed there) | Apache-2.0 (code; the weights' model cards on Hugging Face say the same, checked 2026-12-24) | Reads shirt numbers on the identity stage's crops (`--stage numbers`, `configs/numbers.yaml`, Phase M4 step 3; the captain agreed 2026-12-24). The published jersey-number pipeline built on it (github.com/mkoshkina/jersey-number-pipeline) has no standard license and the SoccerNet jersey data none, so neither is used |
| ResNet-50 ImageNet-1k weights (`IMAGENET1K_V2`; ResNet-18 and -34 likewise) | download.pytorch.org via torchvision 0.29, cached in `models/pretrained/torchvision/` and checked against the hash in the file name | torchvision is BSD-3-Clause; torchvision says its pretrained weights may carry terms from the data they were trained on (ImageNet's terms are for non-commercial research and education) | The starting backbone of the pitch keypoint model (`pretrained: true` in `configs/keypoints.yaml`, Phase M3). Our fine-tuned weights stay in `models/` and Drive, never in git; `pretrained: false` trains from scratch instead |

COCO itself (the images these were trained on) is CC BY 4.0 for the annotations, with images under their Flickr terms; we don't use the dataset directly.

Before using another model or dataset, add a row: its name, source URL, license, what that license allows (commercial use? redistribution?), and where we use it.
