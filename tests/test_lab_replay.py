"""Challenge replays: a round is data (ticks + frames), and reading it back is bounded."""

from __future__ import annotations

import json

import pytest

from ugv.lab import replay


def test_log_roundtrips_header_rows(tmp_path):
    log = replay.ReplayLog(tmp_path)
    log.start("r1", {"seed": 7, "env": "lab", "model": "m"})
    log.row("r1", {"k": "t", "t": 0.0, "car": [0, 0, 0]})
    log.row("r1", {"k": "f", "t": 0.1, "det": [[0, 1.0, 2.0]]})
    log.row("r1", {"k": "t", "t": 0.1, "outcome": "collision"})
    log.close("r1")

    rec = replay.read_replay("r1", tmp_path)
    assert rec["header"]["seed"] == 7
    assert [r["k"] for r in rec["rows"]] == ["t", "f", "t"]
    listed = replay.list_replays(tmp_path)
    assert listed[0]["name"] == "r1"
    assert listed[0]["outcome"] == "collision"
    assert listed[0]["seconds"] == pytest.approx(0.1)


def test_rows_after_close_are_dropped(tmp_path):
    log = replay.ReplayLog(tmp_path)
    log.start("r2", {"seed": 1})
    log.close("r2")
    log.row("r2", {"k": "t", "t": 9.9})
    assert replay.read_replay("r2", tmp_path)["rows"] == []


def test_replay_name_is_a_stem_not_a_path(tmp_path):
    replay.ReplayLog(tmp_path).start("keep", {"seed": 1})
    with pytest.raises(FileNotFoundError):
        replay.read_replay("../../etc/passwd", tmp_path)


def test_list_skips_unreadable_files(tmp_path):
    (tmp_path / "broken.jsonl").write_text("{not json}\n")
    replay.ReplayLog(tmp_path).start("good", {"seed": 2})
    assert [r["name"] for r in replay.list_replays(tmp_path)] == ["good"]


def test_header_line_is_not_a_row(tmp_path):
    log = replay.ReplayLog(tmp_path)
    log.start("r3", {"seed": 3})
    log.close("r3")
    raw = json.loads((tmp_path / "r3.jsonl").read_text().splitlines()[0])
    assert raw["k"] == "h" and raw["seed"] == 3
