"""Challenge replays: every round recorded as data, not pictures.

One JSON Lines file per round under `runs/challenge_replays/`: a header row with the round's
setup (seed, start, faults, camera errors, environment, model) and then two kinds of rows, a
`t` row per simulation tick (car pose, velocity, estimate, state) and an `f` row per camera
frame (the mount the browser drew, the network's keypoints and box, inference time).

The Lab re-renders a replay in the same 3D scene, so a round can be watched from any viewpoint
and any instant without keeping pixels. Nothing here invents state: rows are what the server saw.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "runs/challenge_replays"
KEEP = 40  # rounds kept; older files are deleted, newest first


class ReplayLog:
    """Append-only writer for challenge rounds; one open file per live session."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = Path(root)
        self._fh: dict[str, object] = {}
        self._lock = threading.Lock()

    def start(self, sid: str, header: dict) -> None:
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            self._prune()
            f = (self.root / f"{sid}.jsonl").open("w")
            f.write(json.dumps({"k": "h", **header}) + "\n")
            f.flush()
            self._fh[sid] = f

    def row(self, sid: str, row: dict) -> None:
        with self._lock:
            f = self._fh.get(sid)
            if f is None:
                return
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def close(self, sid: str) -> None:
        with self._lock:
            f = self._fh.pop(sid, None)
            if f is not None:
                f.close()

    def _prune(self) -> None:
        files = sorted(self.root.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[KEEP:]:
            old.unlink(missing_ok=True)


LOG = ReplayLog()


def list_replays(root: Path = ROOT) -> list[dict]:
    """Newest first: `{name, t, seed, outcome, seconds}` read from each header and last row."""
    out: list[dict] = []
    if not Path(root).is_dir():
        return out
    for p in sorted(Path(root).glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        header: dict = {}
        last: dict = {}
        try:
            with p.open() as f:
                for i, line in enumerate(f):
                    if i == 0:
                        header = json.loads(line)
                    last = json.loads(line)
        except (OSError, ValueError):
            continue
        out.append(
            {
                "name": p.stem,
                "t": header.get("wall", 0),
                "seed": header.get("seed"),
                "env": header.get("env"),
                "outcome": last.get("outcome") or "",
                "seconds": round(float(last.get("t") or 0), 1),
            }
        )
    return out


def read_replay(name: str, root: Path = ROOT) -> dict:
    """`{header, rows}` for one round; `name` is a file stem, never a path."""
    p = Path(root) / f"{Path(name).stem}.jsonl"
    if not p.is_file():
        raise FileNotFoundError(p.name)
    header: dict = {}
    rows: list[dict] = []
    with p.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("k") == "h":
                header = row
            else:
                rows.append(row)
    return {"header": header, "rows": rows}
