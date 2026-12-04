# 0005. Annotation tool

- Status: Accepted (the captain, 2026-12-03)
- Date: 2026-12-03

## Context

Phases M1–M4 need labels on our own frames:

- boxes for player, goalkeeper, referee and ball;
- pitch keypoints in our custom schema;
- shirt numbers;
- later, events.

The ball is small and fast, so labeling it across consecutive frames should be quick. The frames show teammates, so they must stay private. We label on the Mac and train in Colab.

## Options

- **CVAT.** Open source (MIT), and runs on the Mac with Docker. It's built for video: it can interpolate a track between keyframes, which helps with the ball. It handles boxes, keypoint skeletons and attributes (for shirt numbers), and exports YOLO and COCO formats. It's heavier to run (several containers) and its interface is less polished.
- **Label Studio.** Open source (Apache-2.0) and installs with pip. Its labeling setups are flexible, but video annotation isn't its main focus.
- **Roboflow.** Runs in the browser and is the easiest to start with. It versions datasets, exports straight to Colab, and is what the `roboflow/sports` reference uses. But our frames would live in Roboflow's cloud, and its free plan has historically made projects public, which would publish teammates' images. Check the current plans before choosing it.

## Decision

**CVAT, self-hosted on the Mac.** The datasets it exports are kept with the rest of our data (`docs/storage.md`). The first labeling session is a trial on 24 frames, to time the work and catch problems with the setup.

## Setup (Phase M1)

- CVAT v2.84.0 in `~/cvat`, started with `make cvat-up`. Its server and UI images are published for amd64 only, so they run under Docker's x86 emulation on Apple Silicon. That's fine for labeling.
- `tools/cvat/docker-compose.override.yml` binds CVAT to `127.0.0.1`. By default it would be reachable from the whole local network.
- The admin login is created by `make cvat-admin` and stored in the gitignored `.env`.
- `saha cvat setup` creates the project with the labels in `ml/configs/cvat.yaml` (they match `docs/labeling.md`). `saha cvat push <dataset>` uploads a frame set as a task.

## Consequences

- Labels never leave our machines and Drive.
- CVAT has to be running (`make cvat-up`) for a labeling session. It uses a few GB of RAM while it runs; `make cvat-down` stops it and keeps the labels.
- Upgrading CVAT means changing the pinned version in the Makefile and in `pyproject.toml` (`cvat-sdk`) together.
