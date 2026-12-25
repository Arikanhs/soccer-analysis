"""`saha videos catalog`: every channel video and what it is used for, derived from the data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saha_ml.ingest.catalog import Listing, played_date, run_catalog


def test_the_date_played_is_read_from_the_title_or_the_description() -> None:
    assert played_date("2026-12-16 Sunderland vs Us (3-4 Win)") == "2026-12-16"
    assert played_date("12-2-2026 WMS vs Us (1-8 Win!)") == "2026-12-02"
    assert played_date("11-11-26 Nova vs Us (7-4 loss)") == "2026-11-11"
    assert played_date("Us vs Them (9-7 Loss)", "09-23-2026 @ 8:40pm") == "2026-09-23"
    assert (
        played_date("Them vs Us (5-5)", "Game 9 of the season on 10/07/2026 @ 6pm") == "2026-10-07"
    )
    assert played_date("Them vs Us", "Wednesday, September 30, 2026 @ 10:30pm") == "2026-09-30"
    assert played_date("Them vs Us (3-8 WIN)", "") is None  # a score isn't a date
    assert played_date("13-45-2026") is None


def _match(root: Path, match_id: str, youtube_id: str) -> Path:
    v = root / "videos" / match_id
    v.mkdir(parents=True)
    (v / "video.json").write_text(json.dumps({"source": {"youtube_id": youtube_id}}))
    m = root / "matches" / match_id
    m.mkdir(parents=True)
    return m


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_each_videos_use_comes_from_the_configs_and_the_data_and_notes_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    golden = _match(tmp_path, "2026-10-21", "gold0000000")  # golden.yaml's match
    checked = _match(tmp_path, "2026-11-11", "chck0000000")
    unchecked = _match(tmp_path, "2026-12-02", "unch0000000")
    partial = _match(tmp_path, "2026-09-23", "part0000000")
    for m in (golden, checked, unchecked):
        _write(m / "identity" / "groups.json", {})
    _write(checked / "labels" / "identities.json", {"groups": [{"name": "A"}, {"name": None}]})
    _write(unchecked / "labels" / "teach.json", {"answers": [{}, {}, {}]})
    _write(
        partial / "detect" / "detect.json",
        {"n_frames": 3600, "chunks": {"0": {"start": 0, "end": 1800}}},
    )
    ids = ["gold0000000", "chck0000000", "unch0000000", "part0000000", "none0000000"]
    listings = [Listing(i, f"video {i}", "2026-12-01", 2700.0, 30.0, "") for i in ids]
    seen: list[dict] = []

    def lister(channel: str, known: dict) -> list[Listing]:
        seen.append(known)
        return listings

    rows = run_catalog("https://example.com/@channel", lister=lister, log=lambda s: None)
    use = {r["youtube_id"]: r["use"] for r in rows}
    assert use["gold0000000"].startswith("test (golden)")
    assert use["chck0000000"].startswith("training, checked")
    assert use["unch0000000"].startswith("training, unchecked")
    assert use["part0000000"] == "being processed"
    assert use["none0000000"] == "not used"
    by_id = {r["youtube_id"]: r for r in rows}
    assert by_id["chck0000000"]["labels"] == {"names": 1}
    assert by_id["unch0000000"]["labels"] == {"teaching answers": 3}
    assert by_id["part0000000"]["stages"] == {"detect": 0.5}
    page = (tmp_path / "videos" / "catalog.md").read_text()
    assert "detect 50%" in page and "| 2026-11-11 |" in page

    # the channel is remembered, known videos aren't fetched again, typed notes survive
    saved = json.loads((tmp_path / "videos" / "catalog.json").read_text())
    saved["notes"] = {"none0000000": "another venue"}
    (tmp_path / "videos" / "catalog.json").write_text(json.dumps(saved))
    rows = run_catalog(lister=lister, log=lambda s: None)
    assert set(seen[1]) == set(ids)
    assert {r["youtube_id"]: r["note"] for r in rows}["none0000000"] == "another venue"


def test_the_catalog_needs_a_channel_the_first_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="no channel"):
        run_catalog(lister=lambda c, k: [], log=lambda s: None)
