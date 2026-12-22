"""CVAT helpers that don't need a running server."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from saha_ml.labeling import cvat


def test_label_spec_matches_the_labeling_guide() -> None:
    spec = cvat.label_spec(cvat.load_cvat_config().projects["detection"])
    by_name = {label["name"]: label for label in spec}
    assert set(by_name) == {"player", "goalkeeper", "referee", "ball", "unusable"}
    assert by_name["unusable"]["type"] == "tag"
    assert by_name["ball"]["attributes"][0]["name"] == "in_play"
    guide = (Path(__file__).parents[2] / "docs" / "labeling.md").read_text(encoding="utf-8")
    for name in by_name:
        assert f"`{name}`" in guide, f"{name} is not described in docs/labeling.md"


def test_pitch_project_labels_are_the_pitch_keypoints() -> None:
    """One point label per keypoint of the pitch config, in its order, each explained in the
    labeling guide, plus the `unusable` frame tag."""
    from saha_ml.config import load_pitch

    spec = cvat.label_spec(cvat.load_cvat_config().projects["pitch"])
    points = [label["name"] for label in spec if label["type"] == "points"]
    assert points == [kp.name for kp in load_pitch().keypoints]
    assert [label["name"] for label in spec if label["type"] == "tag"] == ["unusable"]
    guide = (Path(__file__).parents[2] / "docs" / "labeling.md").read_text(encoding="utf-8")
    for name in points:
        assert f"`{name}`" in guide, f"{name} is not described in docs/labeling.md"


def test_a_dataset_goes_to_the_project_of_its_kind() -> None:
    assert cvat.default_project({}) == "detection"  # frames for boxes have no kind
    assert cvat.default_project({"kind": cvat.CLIPS_KIND}) == "ball"
    assert cvat.default_project({"kind": cvat.PITCH_KIND}) == "pitch"
    assert set(cvat.load_cvat_config().projects) >= {"detection", "ball", "pitch"}


def test_credentials_come_from_env_or_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CVAT_USER", raising=False)
    monkeypatch.delenv("CVAT_PASSWORD", raising=False)
    env = tmp_path / ".env"
    env.write_text("# comment\nCVAT_USER=admin\nCVAT_PASSWORD='s3cret=x'\n")
    assert cvat.credentials(env) == ("admin", "s3cret=x")
    monkeypatch.setenv("CVAT_PASSWORD", "from-env")
    assert cvat.credentials(env) == ("admin", "from-env")
    monkeypatch.delenv("CVAT_PASSWORD")
    with pytest.raises(RuntimeError, match="no CVAT login"):
        cvat.credentials(tmp_path / "missing.env")


def test_dataset_images(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no images/ folder"):
        cvat.dataset_images(tmp_path)
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "b.jpg").write_bytes(b"x")
    (tmp_path / "images" / "a.jpg").write_bytes(b"x")
    (tmp_path / "images" / "notes.txt").write_text("skip me")
    assert [p.name for p in cvat.dataset_images(tmp_path)] == ["a.jpg", "b.jpg"]


def _labels() -> list[SimpleNamespace]:
    in_play = SimpleNamespace(id=11, default_value="true")
    return [
        SimpleNamespace(id=1, name="player", attributes=[]),
        SimpleNamespace(id=4, name="ball", attributes=[in_play]),
    ]


def test_prefill_shapes_become_cvat_rectangles() -> None:
    record = {
        "images": {
            "a.jpg": [{"label": "player", "box": [1, 2, 30, 80], "score": 0.9}],
            "b.jpg": [{"label": "ball", "box": [100, 100, 113, 113], "score": 0.4}],
        }
    }
    player, ball = cvat.prefill_shapes(record, {"a.jpg": 0, "b.jpg": 1}, _labels())
    assert (player["frame"], player["label_id"], player["points"]) == (0, 1, [1, 2, 30, 80])
    assert player["source"] == "auto" and player["occluded"] is False
    assert (ball["frame"], ball["label_id"], ball["score"]) == (1, 4, 0.4)
    assert ball["attributes"] == [{"spec_id": 11, "value": "true"}]
    with pytest.raises(RuntimeError, match="not in the task"):
        cvat.prefill_shapes(record, {"a.jpg": 0}, _labels())
    record["images"]["a.jpg"][0]["label"] = "coach"
    with pytest.raises(RuntimeError, match="not in the CVAT project"):
        cvat.prefill_shapes(record, {"a.jpg": 0, "b.jpg": 1}, _labels())


def test_prefilled_pitch_points_become_cvat_points() -> None:
    labels = [SimpleNamespace(id=7, name="halfway_far"), SimpleNamespace(id=9, name="post_l_far")]
    record = {
        "images": {
            "a.jpg": [{"label": "halfway_far", "xy": [435.5, 408], "how": "eye"}],
            "b.jpg": [{"label": "post_l_far", "xy": [827, 283.25], "occluded": True}],
        }
    }
    seen, hidden = cvat.point_shapes(record, {"a.jpg": 0, "b.jpg": 5}, labels)
    assert (seen["type"], seen["frame"], seen["label_id"]) == ("points", 0, 7)
    assert seen["points"] == [435.5, 408.0] and seen["occluded"] is False
    assert seen["source"] == "auto"
    assert (hidden["frame"], hidden["label_id"], hidden["occluded"]) == (5, 9, True)
    with pytest.raises(RuntimeError, match="not in the task"):
        cvat.point_shapes(record, {"a.jpg": 0}, labels)
    record["images"]["a.jpg"][0]["label"] = "circle_l"
    with pytest.raises(RuntimeError, match="not in the CVAT project"):
        cvat.point_shapes(record, {"a.jpg": 0, "b.jpg": 5}, labels)


def test_only_untouched_jobs_get_prefilled_points() -> None:
    def job(state, shapes=()):
        labels = SimpleNamespace(shapes=list(shapes), tags=[], tracks=[])
        return SimpleNamespace(state=state, get_annotations=lambda: labels)

    assert cvat._untouched(job("new"))
    assert not cvat._untouched(job("in progress"))  # the captain opened and edited it
    assert not cvat._untouched(job("new", shapes=[object()]))  # already pre-filled
    assert cvat.load_cvat_config().projects["pitch"].job_size == 20


def test_push_with_prefill_checks_the_file_before_contacting_cvat(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="saha detect prefill"):
        cvat.push(tmp_path, prefill=True)
    (tmp_path / cvat.PREFILL_FILE).write_text(json.dumps({"images": {"other.jpg": []}}))
    with pytest.raises(RuntimeError, match="doesn't cover"):
        cvat.push(tmp_path, prefill=True)


def test_exports_sort_by_time_after_older_date_only_names(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    morning = cvat.export_path(tmp_path, datetime(2026, 12, 4, 9, 5, tzinfo=UTC))
    evening = cvat.export_path(tmp_path, datetime(2026, 12, 4, 21, 0, tzinfo=UTC))
    assert morning.name == "cvat-images-1.1_2026-12-04T090500Z.zip"
    older = tmp_path / "labels" / "cvat-images-1.1_2026-12-03.zip"  # the trial's manual export
    assert sorted([evening, older, morning]) == [older, morning, evening]


def test_match_prefilled_never_touches_changed_boxes() -> None:
    def shape(id_, frame, label_id, points, occluded=False):
        return SimpleNamespace(
            id=id_,
            type="rectangle",
            frame=frame,
            label_id=label_id,
            points=points,
            occluded=occluded,
        )

    shapes = [
        shape(1, 0, 1, [10.0, 20.0, 30.0, 80.0]),  # as pre-filled
        shape(2, 0, 1, [12.0, 20.0, 30.0, 80.0]),  # moved by the captain
        shape(3, 1, 2, [5.0, 5.0, 25.0, 60.0]),  # relabeled to goalkeeper
        shape(4, 1, 1, [40.0, 5.0, 60.0, 60.0], occluded=True),  # marked occluded
        shape(5, 1, 1, [70.00001, 5.0, 90.0, 60.0]),  # as pre-filled (float noise)
    ]
    boxes = {
        "a.jpg": [{"label": "player", "box": [10.0, 20.0, 30.0, 80.0]}],
        "b.jpg": [
            {"label": "player", "box": [5.0, 5.0, 25.0, 60.0]},
            {"label": "player", "box": [40.0, 5.0, 60.0, 60.0]},
            {"label": "player", "box": [70.0, 5.0, 90.0, 60.0]},
            {"label": "player", "box": [10.0, 20.0, 30.0, 80.0]},  # not on this frame
        ],
    }
    ids, found = cvat.match_prefilled(
        shapes, {"a.jpg": 0, "b.jpg": 1}, {"player": 1, "goalkeeper": 2}, boxes
    )
    assert sorted(ids) == [1, 5]
    assert found == {"a.jpg": boxes["a.jpg"], "b.jpg": [boxes["b.jpg"][2]]}


def test_a_dataset_is_named_or_given_as_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.paths import dataset_dir

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "data" / "datasets" / "2026-12-06_golden-boxes"
    folder.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert dataset_dir(Path("2026-12-06_golden-boxes")) == folder
    assert dataset_dir(folder) == folder
    with pytest.raises(FileNotFoundError):  # never a stray new folder where the command runs
        dataset_dir(Path("2026-12-06_golden-boxez"))
    with pytest.raises(FileNotFoundError):  # a path that isn't a folder isn't taken as a name
        dataset_dir(Path("elsewhere") / "2026-12-06_golden-boxes")
