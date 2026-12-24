"""The accuracy history: results read from the reports, kept once, and the page built from them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saha_ml import progress
from saha_ml.paths import repo_root


def _scores(ap: float, labeled: int, kind: str) -> dict:
    return {"kind": kind, "labeled": labeled, "ap": ap, "recall": ap, "precision": 0.9}


def _bakeoff(data: Path, day: int, ball_ap: float) -> Path:
    path = data / "reports" / "detect" / f"bakeoff_2026120{day}T000000Z" / "results.json"
    path.parent.mkdir(parents=True)
    ball = _scores(ball_ap, 46, "ball")
    person = _scores(0.8, 514, "person")
    result = {
        "name": "det-ft",
        "person": person,
        "ball": ball,
        "ms_per_frame": 250.0,
        "roles": [_scores(0.6, 50, "goalkeeper")],
        "by_dataset": {
            "trial": [_scores(0.7, 202, "person"), _scores(ball_ap, 17, "ball")],
            "holdout": [_scores(0.9, 312, "person"), _scores(ball_ap, 29, "ball")],
        },
    }
    report = {
        "datasets": ["trial", "holdout"],
        "created_at": f"2026-12-0{day}T00:00:00+00:00",
        "git_commit": "abc",
        "trained": {"det-ft": "det/2026-12-05_v1"},
        "results": [result],
    }
    path.write_text(json.dumps(report))
    return path


def _ball_eval(data: Path) -> Path:
    path = data / "reports" / "ball" / "eval_2026-12-09T000000Z.json"
    path.parent.mkdir(parents=True)

    def s(recall: float) -> dict:
        one = {"frames": 90, "labeled": 60, "recall": recall, "precision": 0.9, "f1": 0.7}
        return {"all": {**one, "error_px": 2.0}, "per_kind": {"fast": one}}

    result = {"threshold": 0.0, **s(0.6), "per_dataset": {"a": s(0.5), "b": s(0.7)}}
    report = {
        "datasets": {"b": "x.zip", "a": "y.zip"},
        "prefilled": ["b"],
        "results": {"path": result},
        "created_at": "2026-12-09T00:00:00+00:00",
        "git_commit": "abc",
    }
    path.write_text(json.dumps(report))
    return path


@pytest.fixture
def disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SAHA_MODELS_DIR", str(tmp_path / "models"))
    return tmp_path / "data"


def test_results_are_kept_once_and_outlive_their_reports(disk: Path) -> None:
    first = _bakeoff(disk, 5, 0.8)
    new = progress.sync(log=lambda _: None)
    # per scoring dataset, and both together (with the roles)
    assert sorted(e["benchmark"] for e in new) == ["holdout", "trial", "trial + holdout"]
    both = next(e for e in new if e["benchmark"] == "trial + holdout")
    assert both["metrics"]["goalkeeper_ap"] == 0.6 and both["weights"] == "det/2026-12-05_v1"
    assert both["labeled"] == {"people": 514, "balls": 46}
    assert progress.sync(log=lambda _: None) == []

    first.unlink()
    _bakeoff(disk, 6, 0.9)
    assert len(progress.sync(log=lambda _: None)) == 3
    log, page = progress.files()
    assert len(progress.read_log(log)) == 6
    text = page.read_text()
    assert "| 2026-12-05 | det-ft (`det/2026-12-05_v1`) | 80.0 |" in text
    assert "| 2026-12-06 | det-ft (`det/2026-12-05_v1`) | **90.0** |" in text
    assert "Labeled: 202 people, 17 balls." in text
    assert "Nothing measured yet." in text  # the golden match, so far


def test_ball_results_per_dataset_keep_the_prefill_note(disk: Path) -> None:
    _ball_eval(disk)
    new = {e["benchmark"]: e for e in progress.sync(log=lambda _: None)}
    assert set(new) == {"a + b", "a", "b"}
    assert new["a"]["metrics"]["recall"] == 0.5 and new["a"]["notes"] == []
    assert "pre-fill" in new["b"]["notes"][0] and "pre-fill" in new["a + b"]["notes"][0]
    assert new["a + b"]["metrics"]["fast_recall"] == 0.6
    assert new["a + b"]["labeled"] == {"balls": 60, "frames": 90}


def test_a_validation_eval_joins_its_training_runs_table(disk: Path) -> None:
    path = _ball_eval(disk).with_name("valid_2026-12-09T000000Z.json")
    report = json.loads(path.with_name("eval_2026-12-09T000000Z.json").read_text())
    report["split"] = "validation"
    report["model"] = "wasb-1024/2026-12-12_v2"
    path.write_text(json.dumps(report))
    new = progress.sync(log=lambda _: None)
    valid = [e for e in new if e["kind"] == "validation"]
    # one result per method, all clips together (no per-dataset split), in the same table as the
    # training run's own validation score on these datasets
    assert [e["benchmark"] for e in valid] == [progress.own_validation(["a", "b"])]
    assert valid[0]["benchmark"] == "own validation slice of a + b"
    assert "pre-fill" in valid[0]["notes"][0]
    assert {e["kind"] for e in new} == {"test", "validation"}


def test_training_and_tracking_runs_are_read(disk: Path, tmp_path: Path) -> None:
    folder = tmp_path / "models" / "wasb-512" / "2026-12-10_v1"
    folder.mkdir(parents=True)
    valid = {"frames": 90, "labeled": 27, "recall": 0.5, "precision": 0.6, "f1": 0.55}
    (folder / "train.json").write_text(
        json.dumps(
            {
                "run": {"name": "wasb-512", "epochs": 30},
                "epochs": 2,
                "limit": None,
                "datasets": {"clips": "x.zip"},
                "threshold": 0.5,
                "valid": {**valid, "error_px": 2.4},
                "created_at": "2026-12-10T00:00:00+00:00",
            }
        )
    )
    track = disk / "matches" / "m1" / "track" / "track.json"
    track.parent.mkdir(parents=True)
    track.write_text(
        json.dumps(
            {
                "match_id": "m1",
                "settings": {"detect": {"candidate": "det-ft"}},
                "processed_frames": 100,
                "tracklets": 20,
                "tracklet_seconds": {"median": 6.2},
                "people_per_frame_median": 9,
                "ball": {"frames_seen": 50, "frames_filled": 10},
                "created_at": "2026-12-10T01:00:00+00:00",
            }
        )
    )
    positions = disk / "matches" / "m1" / "positions" / "positions.json"
    positions.parent.mkdir(parents=True)
    zones = {"left third, near half": 0.4, "right third, near half": 0.2}
    visibility = {"frames": 100, "player_visibility": 0.6, "pitch_in_picture": 0.4, "zones": zones}
    positions.write_text(
        json.dumps(
            {
                "match_id": "m1",
                "boxes": 900,
                "kept": 891,
                "visibility": visibility,
                "created_at": "2026-12-10T02:00:00+00:00",
            }
        )
    )
    went_on = tmp_path / "models" / "wasb-1024" / "2026-12-11_v1c"
    went_on.mkdir(parents=True)
    (went_on / "train.json").write_text(
        json.dumps(
            {
                "run": {"name": "wasb-1024", "epochs": 30},
                "epochs": 30,
                "limit": None,
                "datasets": {"clips": "x.zip"},
                "threshold": 0.3,
                "valid": {**valid, "error_px": 2.0},
                "resumed_from": {
                    "weights": "wasb-1024/2026-12-11_v1b/best.pt",
                    "epoch": 16,
                    "first_epoch": 20,
                },
                "resumed_at": [25],
                "created_at": "2026-12-11T00:00:00+00:00",
            }
        )
    )
    entries = progress.sync(log=lambda _: None)
    new = {e["area"]: e for e in entries if e["weights"] != "wasb-1024/2026-12-11_v1c"}
    assert new["ball"]["kind"] == "validation" and new["ball"]["notes"] == [
        "stopped after 2 of 30 epochs"
    ]
    assert next(e for e in entries if e["weights"] == "wasb-1024/2026-12-11_v1c")["notes"] == [
        "went on at epoch 20 from wasb-1024/2026-12-11_v1b/best.pt (epoch 16), with a fresh "
        "optimizer",
        "cut off, and continued from its last epoch at epoch 25",
    ]
    assert new["tracking"]["metrics"]["ball_placed_share"] == 0.6
    seen = new["visibility"]
    assert seen["metrics"]["player_visibility"] == 0.6 and seen["metrics"]["kept_share"] == 0.99
    assert seen["notes"] == ["least seen: the right third, near half"]
    text = progress.files()[1].read_text()
    assert "Processed: 100 frames." in text
    assert (
        "| 2026-12-10 | wasb-512 (`wasb-512/2026-12-10_v1`) | 50.0 | 60.0 | 55.0 | 2.4 | 0.50 |"
        in text
    )


def test_a_teams_run_and_its_check_on_the_captains_labels_are_read(disk: Path) -> None:
    path = disk / "matches" / "m1" / "teams" / "teams.json"
    path.parent.mkdir(parents=True)
    check = {
        "said_on": "2026-12-23",
        "boxes": 114,
        "team_right_share": 0.97,
        "team_boxes": 114,
        "keeper_right_share": 1.0,
        "keeper_boxes": 22,
        "measures": {"team_flagged": {"right": 2, "total": 5}},
        "wrong": [{"crop": 45}, {"crop": 51}, {"crop": 45}],
    }
    report = {
        "match_id": "m1",
        "pieces": 2210,
        "kit_cuts": 144,
        "role_cuts": 67,
        "goalkeeper_pieces": 197,
        "referee_pieces_by_detector": 57,
        "boxes_with_team": 97,
        "kept_boxes": 100,
        "halftime_s": 1440.0,
        "labels_check": check,
        "created_at": "2026-12-23T00:00:00+00:00",
    }
    path.write_text(json.dumps(report))
    new = {e["kind"]: e for e in progress.sync(log=lambda _: None) if e["area"] == "teams"}
    assert new["run"]["metrics"]["halftime_min"] == 24.0
    assert new["run"]["metrics"]["boxes_with_team_share"] == 0.97
    dev = new["development"]
    assert dev["benchmark"] == "m1: the captain's crop-sheet answers of 2026-12-23"
    assert dev["metrics"]["flagged_team_right_share"] == 0.4
    assert dev["metrics"]["flagged_keeper_right_share"] is None
    assert dev["notes"] == ["still wrong: crops 45, 51"]
    assert "Teams on the captain's crop-sheet answers" in progress.files()[1].read_text()


def test_a_broken_report_is_skipped_with_a_warning(disk: Path) -> None:
    bad = disk / "reports" / "ball" / "eval_broken.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{}")
    said: list[str] = []
    assert progress.sync(log=said.append) == []
    assert said and "eval_broken.json" in said[0]


def test_the_same_result_again_is_counted_not_repeated() -> None:
    def e(date: str, ap: float) -> dict:
        return progress.entry(
            area="detector",
            kind="test",
            benchmark="trial",
            subject="m",
            date=date,
            source="s",
            metrics={"ball_ap": ap, "ms_per_frame": float(date[-1])},
        )

    text = progress.render([e("2026-12-01", 0.5), e("2026-12-02", 0.5), e("2026-12-03", 0.6)])
    assert "| 2026-12-01 | m | 50.0 | 1 | the same 2 times |" in text
    assert "| 2026-12-03 | m | **60.0** | 3 |  |" in text


def test_the_committed_page_matches_the_log(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SAHA_PROGRESS_DIR")
    log, page = progress.files()
    assert log.is_relative_to(repo_root()) and page.is_relative_to(repo_root())
    if not log.exists():
        pytest.skip("no accuracy history yet")
    entries = progress.read_log(log)
    assert len({e["id"] for e in entries}) == len(entries), "a result is in the log twice"
    assert page.read_text() == progress.render(entries), "run `saha progress`"
