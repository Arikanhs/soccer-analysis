# 0005. Annotation tool

- Status: Proposed. Decide with the captain in Phase M1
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

## Recommendation

**CVAT, self-hosted on the Mac**, with the datasets it exports stored in Drive (`docs/storage.md`). Before deciding, label about 20 of our frames in it, including the ball and keypoints.

## Consequences

- Labels never leave our machines and Drive.
- Someone has to start CVAT's containers (`docker compose`) before a labeling session. Phase M1 documents this in `docs/labeling.md`.
