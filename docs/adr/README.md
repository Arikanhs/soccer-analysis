# Architecture decision records

One file per decision, named `NNNN-short-title.md`. To change a decision, write a new record and mark the old one "Superseded by NNNN". Don't rewrite history.

| # | Decision | Status |
|---|---|---|
| [0001](0001-stack.md) | Stack and tooling | Accepted |
| [0002](0002-detector-licensing.md) | Detector licensing | Steps 1–2 superseded by 0007 |
| [0003](0003-mac-colab-workflow.md) | Mac + Colab workflow | Accepted |
| [0004](0004-website-hosting.md) | Website hosting | Proposed; confirm in W5 |
| [0005](0005-annotation-tool.md) | Annotation tool | Accepted: CVAT, self-hosted |
| [0006](0006-web-data-access.md) | Web data access, demo data and the auth stub | Accepted |
| [0007](0007-detector-choice.md) | Detector choice by measurement, and a separate ball model | Accepted; round 2 (fine-tuned) picks the people detector |
| [0008](0008-tracker-camera-motion.md) | People tracker: BoT-SORT with camera-motion compensation | Accepted |
| [0009](0009-camera-model.md) | Pitch registration: a fixed mounting and four numbers per frame | Accepted |

## Template

```markdown
# NNNN. Title

- Status: Proposed | Accepted | Superseded by NNNN
- Date: YYYY-MM-DD

## Context
The situation and constraints that call for a decision.

## Decision
What we will do.

## Consequences
What gets easier, what gets harder, and what would make us revisit it.
```
