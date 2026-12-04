"""Where a match's video and run folder live.

Locally that is ``data_dir/matches/<id>/``. A cloud deployment keeps the
same layout on a disk the API and workers share, or swaps this class for
one that syncs the folder with object storage (Supabase Storage, S3); the
rest of the API only talks to this interface.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}
CURRENT_RUN = "current_run"  # names the run folder in use; without it, ``run``


class LocalStorage:
    def __init__(self, data_dir: Path):
        self.root = Path(data_dir) / "matches"
        self.root.mkdir(parents=True, exist_ok=True)

    def match_dir(self, match_id: str) -> Path:
        return self.root / match_id

    def video_path(self, match_id: str, ext: str) -> Path:
        return self.match_dir(match_id) / f"video{ext}"

    def web_video_path(self, match_id: str) -> Path:
        """An H.264 copy of the video, made when browsers cannot show the original."""
        return self.match_dir(match_id) / "video.web.mp4"

    def cuts_dir(self, match_id: str) -> Path:
        """Clips cut from typed times. Kept outside the run folder, so analysing again leaves them."""
        return self.match_dir(match_id) / "cuts"

    def cut_path(self, match_id: str, cut_id: str) -> Path:
        """A cut's H.264 copy, which every browser plays."""
        return self.cuts_dir(match_id) / f"{cut_id}.mp4"

    def delete_cut(self, match_id: str, cut_id: str) -> None:
        for f in self.cuts_dir(match_id).glob(f"*{cut_id}*"):
            f.unlink(missing_ok=True)

    def run_dir(self, match_id: str) -> Path:
        """The folder of the match's current analysis: ``run``, or the one ``current_run`` names."""
        pointer = self.match_dir(match_id) / CURRENT_RUN
        try:
            name = pointer.read_text().strip()
        except OSError:
            name = ""
        return self.match_dir(match_id) / (name if name.startswith("run") and "/" not in name else "run")

    def run_file(self, match_id: str, rel: str) -> Path | None:
        """Resolve a path inside the run folder, refusing anything outside it."""
        base = self.run_dir(match_id).resolve()
        target = (base / rel).resolve()
        if base not in target.parents or not target.is_file():
            return None
        return target

    def reset_run(self, match_id: str) -> Path:
        """A fresh, empty run folder for a new analysis, made the current one.

        Each analysis gets a folder of its own. On Windows a file that is
        open (a video the browser is still streaming) can't be deleted, so
        wiping and reusing one folder failed with FileExistsError and left
        old files behind; now old folders are only cleared up afterwards,
        and whatever is still locked goes at the next analysis.
        """
        base = self.match_dir(match_id)
        base.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run = base / f"run-{stamp}"
        n = 1
        while run.exists():
            n += 1
            run = base / f"run-{stamp}-{n}"
        run.mkdir()
        tmp = base / f"{CURRENT_RUN}.tmp"
        tmp.write_text(run.name)
        tmp.replace(base / CURRENT_RUN)
        for old in base.glob("run*"):
            if old.is_dir() and old != run:
                shutil.rmtree(old, ignore_errors=True)
        return run

    def delete(self, match_id: str) -> None:
        shutil.rmtree(self.match_dir(match_id), ignore_errors=True)
