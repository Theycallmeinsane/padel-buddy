"""HTTP API used by the web app (and later the Android and desktop apps).

Flow for one match:

    POST /matches                         create, get an id
    PUT  /matches/{id}/video              upload, in resumable chunks (Content-Range)
    GET  /matches/{id}/frame?t=5          a still frame to click the court on
    PUT  /matches/{id}/calibration        the clicked points (optional: enables tracking)
    POST /matches/{id}/calibration/auto   find the court from its lines; proposes points, saves nothing
    POST /matches/{id}/analyze            queue the engine
    GET  /matches/{id}                    status and progress, and how far live results reach
    GET  /matches/{id}/results            tracking, clips, ball, shots and report (so far, while analysing)
    GET  /matches/{id}/files/{path}       any output: clips, reel, heatmaps, overlay data
    PUT  /matches/{id}/players            name the players: {"names": {"P1": "Maya"}}
    POST /matches/{id}/tags               name the person at a spot at a moment (fixes mix-ups too)
    DELETE /matches/{id}/tags/{tag}       take a tag back
    POST /matches/{id}/fixes              fallback: from a moment, the player shown as P1 is really P3
    DELETE /matches/{id}/fixes/{fix}      take a fix back
    POST /matches/{id}/cuts               cut clips from typed times: {"ranges": [{"start_s", "end_s", "name"}]}
    GET  /matches/{id}/cuts/{cut}/video   one cut, to play (H.264)
    GET  /matches/{id}/cuts/{cut}/original  one cut, to download in the camera's quality
    DELETE /matches/{id}/cuts/{cut}       delete a cut
    POST /matches/{id}/checks             a name checked by hand, to score the tracking (never fed to it)
    DELETE /matches/{id}/checks/{check}   take a check back
    GET  /matches/{id}/checks/score       how often the tracking names the checked people right
    PUT  /matches/{id}/points/{n}         move point n's start and end by hand: {"start_s", "end_s"}
    DELETE /matches/{id}/points/{n}       back to the split the analysis found
    GET  /matches/{id}/players/{P1..P4}   one player: numbers, shots, highlights, reel
    GET  /matches/{id}/report.md          the match report, with names
    GET  /people                          everyone named in any match
    GET  /people/{name}                   one person across all their matches

Run with ``padel-api`` (or ``uvicorn padel_api.main:create_app --factory``).
``padel-buddy`` (see ``local.py``) runs the API, a worker and the web app in
one process for use on your own computer.
"""

from __future__ import annotations

import logging
import gzip
import hashlib
import json
import re
import secrets
from collections.abc import Iterator
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import __version__, jobs
from .db import Database, Job, Match, mode_of, new_id, now
from .schemas import (
    AnalyzeIn, AutoCalibrationOut, CalibrationIn, CalibrationOut, CheckIn, CheckOut, CutOut, CutsIn, FixIn, FixOut, JobOut, Keypoint, LiveOut, MatchCreate,
    MatchOut, ModeIn, PersonOut, PlayerNamesIn, PointEditIn, PlayerOut, TagIn, TagOut, UploadStatus,
)
from .settings import Settings, get_settings
from .storage import ALLOWED_VIDEO_EXTS, LocalStorage

_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")
PLAYER_IDS = ("P1", "P2", "P3", "P4")

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db_url)
    db.create_all()
    storage = LocalStorage(settings.data_dir)

    app = FastAPI(title="Padel Buddy API", version=__version__)
    app.state.db = db
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    def get_session() -> Iterator[Session]:
        yield from db.session()

    # Closed when the endpoint returns, not once the response is sent: a browser
    # streams a video or clip for as long as it plays, and a connection held for
    # each stream ran the pool dry.
    session_dep = Depends(get_session, scope="function")

    def require_token(
        authorization: str | None = Header(None), token: str | None = Query(None)
    ) -> None:
        if not settings.api_token:
            return
        given = token or (authorization or "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(given, settings.api_token):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong API token")

    def load_match(match_id: str, session: Session = session_dep) -> Match:
        match = session.get(Match, match_id)
        if match is None:
            raise HTTPException(404, "Match not found")
        return match

    auth = [Depends(require_token)]

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "version": __version__}

    @app.get("/court/keypoints", dependencies=auth)
    def keypoints() -> list[Keypoint]:
        from padel_engine import court

        return [Keypoint(name=n, x_m=x, y_m=y) for n, (x, y) in court.KEYPOINTS.items()]

    def match_out(match: Match) -> MatchOut:
        return _match_out(match, storage.run_dir(match.id))

    # -- matches ----------------------------------------------------------

    @app.post("/matches", status_code=201, dependencies=auth)
    def create_match(body: MatchCreate, session: Session = session_dep) -> MatchOut:
        ext = Path(body.filename).suffix.lower() or ".mp4"
        if ext not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(415, f"Unsupported video type {ext}; use one of {sorted(ALLOWED_VIDEO_EXTS)}")
        _check_size(body.size, settings)
        match = Match(title=body.title, video_ext=ext, video_size=body.size, mode=body.mode)
        session.add(match)
        session.commit()
        storage.match_dir(match.id).mkdir(parents=True, exist_ok=True)
        return match_out(match)

    @app.get("/matches", dependencies=auth)
    def list_matches(session: Session = session_dep) -> list[MatchOut]:
        rows = session.scalars(select(Match).order_by(Match.created_at.desc())).all()
        return [match_out(m) for m in rows]

    @app.get("/matches/{match_id}", dependencies=auth)
    def get_match(match: Match = Depends(load_match)) -> MatchOut:
        return match_out(match)

    @app.delete("/matches/{match_id}", status_code=204, dependencies=auth)
    def delete_match(match: Match = Depends(load_match), session: Session = session_dep) -> Response:
        match = session.merge(match)
        if any(j.status in jobs.BUSY for j in match.jobs) and jobs.request_stop(session, match, settings.stale_job_s):
            # The worker still has the run folder open; the page deletes again once it has stopped.
            raise HTTPException(409, "Stopping the analysis first; delete the match again in a few seconds")
        session.delete(match)
        session.commit()
        storage.delete(match.id)
        return Response(status_code=204)

    # -- upload -----------------------------------------------------------

    @app.get("/matches/{match_id}/video/status", dependencies=auth)
    def upload_status(match: Match = Depends(load_match)) -> UploadStatus:
        return _upload_status(match)

    @app.put("/matches/{match_id}/video", dependencies=auth)
    async def upload_video(
        request: Request,
        match: Match = Depends(load_match),
        session: Session = session_dep,
        content_range: str | None = Header(None),
    ) -> UploadStatus:
        """Upload the whole file, or one chunk with ``Content-Range: bytes a-b/total``.

        Chunks must start at or before the bytes already received, so after a
        dropped connection the client asks /video/status and carries on from
        ``received``.
        """
        match = session.merge(match)
        if match.status not in ("created", "uploading"):
            raise HTTPException(409, f"Upload already finished (status {match.status})")

        start, end, total = 0, None, None
        if content_range:
            m = _RANGE.fullmatch(content_range.strip())
            if not m:
                raise HTTPException(400, "Content-Range must look like 'bytes 0-1048575/52428800'")
            start, end = int(m[1]), int(m[2])
            total = None if m[3] == "*" else int(m[3])
        if total is not None:
            _check_size(total, settings)
            match.video_size = total
        if start > match.video_received:
            raise HTTPException(
                409, f"Chunk starts at {start} but only {match.video_received} bytes are stored; resume from there"
            )

        path = storage.video_path(match.id, match.video_ext)
        path.parent.mkdir(parents=True, exist_ok=True)
        limit = int(settings.max_upload_gb * 1024**3)
        written = 0
        with open(path, "r+b" if path.exists() else "wb") as fh:
            fh.seek(start)
            async for chunk in request.stream():
                if start + written + len(chunk) > limit:
                    raise HTTPException(413, "Upload exceeds the size limit")
                fh.write(chunk)
                written += len(chunk)
            if not content_range:
                fh.truncate()
        if end is not None and written != end - start + 1:
            raise HTTPException(400, f"Expected {end - start + 1} bytes in this chunk, got {written}")

        match.video_received = max(match.video_received, start + written)
        if not content_range:
            match.video_size = match.video_received
        match.status = "uploading"
        if match.video_size is not None and match.video_received >= match.video_size:
            _finish_upload(match, path, session)
        session.commit()
        return _upload_status(match)

    @app.get("/matches/{match_id}/video", dependencies=auth)
    def get_video(match: Match = Depends(load_match), download: bool = False) -> FileResponse:
        """The match to watch, or with ``download`` the original file exactly as it was uploaded."""
        path = storage.video_path(match.id, match.video_ext)
        if not _uploaded(match) or not path.exists():
            raise HTTPException(404, "Video not uploaded yet")
        if download:
            return FileResponse(path, filename=f"{_file_title(match.title)}{match.video_ext}")
        web = storage.web_video_path(match.id)
        # The browser copy can appear behind this address later: browsers must check, not reuse.
        return FileResponse(web if web.exists() else path, headers={"Cache-Control": "no-cache"})

    @app.get("/matches/{match_id}/original/{rel:path}", dependencies=auth)
    def original_output(rel: str, match: Match = Depends(load_match)) -> FileResponse:
        """A clip, point, highlight reel or condensed match cut from the original video without re-encoding.

        The app's own copies are re-encoded to H.264 so every browser plays
        them; downloads come from here instead, at the camera's quality. Cut
        on first request and kept in the run folder.
        """
        from padel_engine.clips import original_cut

        video = storage.video_path(match.id, match.video_ext)
        found = {n: storage.run_file(match.id, f"{n}.json") for n in ("clips", "report")}
        spans = _original_spans(
            *(json.loads(f.read_bytes()) if f else {} for f in found.values()), rel, match.point_edits or {},
            match.duration_s,
        )
        if not spans or not video.exists():
            raise HTTPException(404, "No such output")
        stem = Path(rel).stem
        key = hashlib.sha1(repr(spans).encode()).hexdigest()[:10]  # live results can move a point
        dest = storage.run_dir(match.id) / "originals" / f"{stem}-{key}{match.video_ext}"
        if not dest.exists():
            original_cut(video, spans, dest)
        return FileResponse(dest, filename=f"{stem}{match.video_ext}")

    # -- calibration ------------------------------------------------------

    @app.get("/matches/{match_id}/frame", dependencies=auth)
    def frame(match: Match = Depends(load_match), t: float = Query(5.0, ge=0)) -> Response:
        import cv2
        from padel_engine.video import read_frame

        if not _uploaded(match):
            raise HTTPException(409, "Upload the video first")
        try:
            img = read_frame(storage.video_path(match.id, match.video_ext), t)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={
            "X-Frame-Width": str(img.shape[1]), "X-Frame-Height": str(img.shape[0]),
        })

    @app.put("/matches/{match_id}/calibration", dependencies=auth)
    def set_calibration(
        body: CalibrationIn, match: Match = Depends(load_match), session: Session = session_dep
    ) -> CalibrationOut:
        from padel_engine.calibration import Calibration, CalibrationError

        try:
            calib = Calibration.from_points(dict(body.points), body.image_size)
        except CalibrationError as exc:
            raise HTTPException(422, str(exc)) from exc
        match = session.merge(match)
        match.calibration = calib.to_dict()
        session.commit()
        return CalibrationOut(
            points_used=sorted(calib.points), reprojection_error_m=calib.reprojection_error_m,
            camera_height_m=calib.camera_height_m(),
        )

    @app.post("/matches/{match_id}/calibration/auto", dependencies=auth)
    def auto_calibration(match: Match = Depends(load_match), t: float = Query(5.0, ge=0)) -> AutoCalibrationOut:
        """Find the court from its white lines; proposes points, saves nothing.

        Frames from a minute of video starting at ``t`` are combined, so players
        walking over the lines don't hide them.
        """
        from padel_engine.autocalibrate import AutoCalibrationError, auto_calibrate
        from padel_engine.render import court_polylines
        from padel_engine.video import read_frame

        if not _uploaded(match):
            raise HTTPException(409, "Upload the video first")
        video = storage.video_path(match.id, match.video_ext)
        frames = []
        for dt in range(0, 60, 10):
            try:
                frames.append(read_frame(video, t + dt))
            except ValueError:
                break
        if not frames:
            raise HTTPException(400, f"Could not read a frame at {t}s")
        try:
            found = auto_calibrate(frames)
        except AutoCalibrationError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:  # never a server error for a picture the finder can't handle
            log.exception("Court finder failed on match %s at %ss", match.id, t)
            raise HTTPException(
                422, f"The court finder hit an error on this frame ({type(exc).__name__}). "
                "Try another frame with the slider, or click the points instead.",
            ) from exc
        calib = found.calibration
        return AutoCalibrationOut(
            image_size=calib.image_size,
            points={n: (float(u), float(v)) for n, (u, v) in calib.points.items()},
            lines=[[(round(float(u), 1), round(float(v), 1)) for u, v in line] for _, line in court_polylines(calib)],
            support=found.support, spread_px=round(found.rms_px, 2), far_error_m=round(found.far_error_m, 2),
            camera_height_m=round(found.camera_height_m, 2), frames_used=found.frames_used,
        )

    @app.get("/matches/{match_id}/calibration", dependencies=auth)
    def get_calibration(match: Match = Depends(load_match)) -> CalibrationIn:
        """The points the court was calibrated with, to reuse for another match filmed by the same camera."""
        if not match.calibration:
            raise HTTPException(404, "This match isn't calibrated")
        return CalibrationIn(image_size=tuple(match.calibration["image_size"]), points=match.calibration["points"])

    @app.delete("/matches/{match_id}/calibration", status_code=204, dependencies=auth)
    def clear_calibration(match: Match = Depends(load_match), session: Session = session_dep) -> Response:
        match = session.merge(match)
        match.calibration = None
        session.commit()
        return Response(status_code=204)

    # -- analysis and results ---------------------------------------------

    @app.post("/matches/{match_id}/analyze", status_code=202, dependencies=auth)
    def analyze(
        body: AnalyzeIn | None = None, match: Match = Depends(load_match), session: Session = session_dep
    ) -> JobOut:
        from padel_engine.config import EngineConfig

        match = session.merge(match)
        if not _uploaded(match):
            raise HTTPException(409, "Upload the video first")
        if jobs.active_job(session, match.id):
            raise HTTPException(409, "This match is already queued or being analysed")
        config = body.config if body else None
        if config:
            try:
                EngineConfig.model_validate(config)
            except ValueError as exc:
                raise HTTPException(422, f"Invalid engine config: {exc}") from exc
        match.point_edits = None  # a new analysis splits the points again, and numbers them afresh
        return _job_out(jobs.enqueue(session, match, config))

    @app.put("/matches/{match_id}/mode", dependencies=auth)
    def set_mode(body: ModeIn, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        """Move a match to the other tab. Its points follow the new rules once it is analysed again."""
        match = session.merge(match)
        if jobs.active_job(session, match.id):
            raise HTTPException(409, "Wait for the analysis to finish or stop it first")
        match.mode = body.mode
        session.commit()
        return match_out(match)

    @app.post("/matches/{match_id}/stop", dependencies=auth)
    def stop(match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        """Stop the analysis: queued work is dropped, a running job stops within a few seconds."""
        match = session.merge(match)
        if jobs.active_job(session, match.id) is None:
            raise HTTPException(409, "Nothing is queued or being analysed")
        jobs.request_stop(session, match, settings.stale_job_s)
        return match_out(match)

    @app.get("/matches/{match_id}/results", dependencies=auth)
    def results(match: Match = Depends(load_match)) -> dict:
        run = storage.run_dir(match.id)
        out = {}
        for key, name in (
            ("tracking", "summary.json"), ("clips", "clips.json"), ("ball", "ball.json"),
            ("shots", "shots.json"), ("report", "report.json"),
        ):
            f = run / name
            out[key] = json.loads(f.read_bytes()) if f.exists() else None
        return out

    # -- players and people -------------------------------------------------

    @app.put("/matches/{match_id}/players", dependencies=auth)
    def name_players(
        body: PlayerNamesIn, match: Match = Depends(load_match), session: Session = session_dep
    ) -> MatchOut:
        unknown = set(body.names) - set(PLAYER_IDS)
        if unknown:
            raise HTTPException(422, f"Players are {', '.join(PLAYER_IDS)}; got {', '.join(sorted(unknown))}")
        match = session.merge(match)
        names = dict(match.player_names or {})
        tags = list(match.tags or [])
        forgot = False
        for pid, name in body.names.items():
            name = _clean_name(name)
            old = names.get(pid)
            if old and old != name:
                # Tags carry the name: a renamed player keeps their tags, a cleared one loses them.
                same = [t for t in tags if _same_name(t["name"], old)]
                forgot |= not name and any(t.get("applied") for t in same)
                tags = [{**t, "name": name} if t in same else t for t in tags if name or t not in same]
            if name:
                names[pid] = name
            else:
                names.pop(pid, None)
        match.player_names = names or None
        match.tags = tags or None
        session.commit()
        if forgot:
            queue_relabel(session, match)
        return match_out(match)

    @app.post("/matches/{match_id}/tags", status_code=201, dependencies=auth)
    def add_tag(body: TagIn, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        """Name the person at a spot in the video at one moment.

        Before analysis the tag waits for it. On a player's box in an
        analysed match the name shows at once, unless an earlier tag gave
        that name (or this player's name) to someone else: then tracking
        mixed people up, and who is who is decided again in the background,
        from the last time that player passed close to someone. A tag on a
        frame rather than a box is placed the same way, in the background.

        A tag saying the person is not a player (a ball fetcher the tracking
        took for one) has no name; the tracking drops them, in the background.
        """
        if body.player is not None and body.player not in PLAYER_IDS:
            raise HTTPException(422, f"Players are {', '.join(PLAYER_IDS)}")
        name = _clean_name(body.name)
        if not name and not body.not_player:
            raise HTTPException(422, "Give the player a name")
        match = session.merge(match)
        tags = list(match.tags or [])
        if body.not_player:
            match.tags = [*tags, _new_tag(body, "", applied=None, not_player=True)]
            session.commit()
            queue_relabel(session, match)
            return match_out(match)
        named = [t for t in tags if not t.get("not_player")]
        names = dict(match.player_names or {})
        name = next((n for n in [*names.values(), *(t["name"] for t in named)] if _same_name(n, name)), name)
        tagged = {t["name"].casefold() for t in named}
        holder = next((pid for pid, n in names.items() if _same_name(n, name)), None)
        current = names.get(body.player) if body.player else None
        shown = body.player is not None and match.status == "done"
        mixed_up = shown and (
            (holder not in (None, body.player) and name.casefold() in tagged)
            or (current is not None and not _same_name(current, name) and current.casefold() in tagged)
        )
        if shown and not mixed_up:
            if holder is not None:
                names.pop(holder)  # a name given without a tag moves to whoever was tagged
            names[body.player] = name
        everyone = {n.casefold() for n in names.values()} | tagged | {name.casefold()}
        if len(everyone) > len(PLAYER_IDS):
            raise HTTPException(
                409, "This match already has four names. Tag one of them, or rename a player in the report first."
            )
        match.tags = [*tags, _new_tag(body, name, applied=True if shown and not mixed_up else None)]
        match.player_names = names or None
        session.commit()
        if mixed_up or not shown or jobs.active_job(session, match.id) is not None:
            # Who is who needs deciding again, or a running job started without this tag.
            queue_relabel(session, match)
        return match_out(match)

    @app.delete("/matches/{match_id}/tags/{tag_id}", dependencies=auth)
    def delete_tag(tag_id: str, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        match = session.merge(match)
        tags = list(match.tags or [])
        gone = next((t for t in tags if t["id"] == tag_id), None)
        if gone is None:
            raise HTTPException(404, "No such tag")
        match.tags = [t for t in tags if t is not gone] or None
        session.commit()
        if gone.get("applied"):
            queue_relabel(session, match)
        return match_out(match)

    # -- checking the tracking ---------------------------------------------

    @app.post("/matches/{match_id}/checks", status_code=201, dependencies=auth)
    def add_check(body: CheckIn, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        """Say who the person at a spot is, to score the tracking. Nothing is re-analysed.

        A second check on the same moment and spot replaces the first, so a
        wrong click is put right by clicking again.
        """
        name = _clean_name(body.name)
        if not name:
            raise HTTPException(422, "Give the player a name")
        match = session.merge(match)
        names = [*(match.player_names or {}).values(), *(c["name"] for c in match.checks or [])]
        name = next((n for n in names if _same_name(n, name)), name)
        kept = [
            c for c in match.checks or []
            if not (abs(c["time_s"] - body.time_s) < 0.05 and abs(c["x"] - body.x) < 30 and abs(c["y"] - body.y) < 30)
        ]
        check = {"id": new_id()[:12], "time_s": round(body.time_s, 3), "x": round(body.x, 1), "y": round(body.y, 1),
                 "name": name}
        match.checks = [*kept, check]
        session.commit()
        return match_out(match)

    @app.delete("/matches/{match_id}/checks/{check_id}", dependencies=auth)
    def delete_check(check_id: str, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        match = session.merge(match)
        checks = list(match.checks or [])
        if not any(c["id"] == check_id for c in checks):
            raise HTTPException(404, "No such check")
        match.checks = [c for c in checks if c["id"] != check_id] or None
        session.commit()
        return match_out(match)

    @app.get("/matches/{match_id}/checks/score", dependencies=auth)
    def check_score(match: Match = Depends(load_match)) -> dict:
        """How often the latest who-is-who names the checked people right, wrong, or not at all."""
        from padel_engine.benchmark import Check, score
        from padel_engine.pipeline import read_tracks

        tracks = storage.run_dir(match.id) / "tracks.csv"
        if not tracks.exists():
            raise HTTPException(409, "The players aren't tracked yet: calibrate the court and analyse the match")
        if not match.checks:
            raise HTTPException(409, "Check some names first")
        return score(read_tracks(tracks), [Check.from_dict(c) for c in match.checks], match.player_names or {})

    @app.post("/matches/{match_id}/fixes", status_code=201, dependencies=auth)
    def add_fix(body: FixIn, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        """Put who is who right by hand, from a moment, when tags can't.

        The player shown as ``player`` there is really ``becomes``: the two
        numbers swap, so each name follows its person again, until the
        tracking next switches either of them (it may be right again from
        there), or until ``end_s``, or with ``to_end`` to the end of the
        match. It overrides the tracking and the tags, and is applied in the
        background like a tag; taking it back undoes it.
        """
        if body.player not in PLAYER_IDS or body.becomes not in PLAYER_IDS:
            raise HTTPException(422, f"Players are {', '.join(PLAYER_IDS)}")
        if body.player == body.becomes:
            raise HTTPException(422, "Choose someone else: that is who is shown there already")
        if body.end_s is not None and body.end_s <= body.start_s:
            raise HTTPException(422, "The end must come after the start")
        match = session.merge(match)
        if match.calibration is None or not (storage.run_dir(match.id) / "segments.json").exists():
            raise HTTPException(409, "Players can be put right once the match is analysed with the court calibrated")
        fix = {
            "id": new_id()[:12], "start_s": round(body.start_s, 3),
            "end_s": None if body.end_s is None else round(body.end_s, 3),
            "player": body.player, "becomes": body.becomes, "to_end": body.to_end and body.end_s is None,
            "created_at": now().isoformat(),
        }
        match.fixes = [*(match.fixes or []), fix]
        session.commit()
        queue_relabel(session, match)
        return match_out(match)

    @app.delete("/matches/{match_id}/fixes/{fix_id}", dependencies=auth)
    def delete_fix(fix_id: str, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        match = session.merge(match)
        fixes = list(match.fixes or [])
        if not any(f["id"] == fix_id for f in fixes):
            raise HTTPException(404, "No such fix")
        match.fixes = [f for f in fixes if f["id"] != fix_id] or None
        session.commit()
        queue_relabel(session, match)
        return match_out(match)

    # -- points moved by hand ------------------------------------------------

    def find_rally(match: Match, index: int) -> dict:
        f = storage.run_file(match.id, "clips.json")
        rallies = json.loads(f.read_bytes()).get("rallies", []) if f else []
        found = next((r for r in rallies if r["index"] == index), None)
        if found is None:
            raise HTTPException(404, "No such point")
        return found

    @app.put("/matches/{match_id}/points/{index}", dependencies=auth)
    def edit_point(
        index: int, body: PointEditIn, match: Match = Depends(load_match), session: Session = session_dep
    ) -> MatchOut:
        """Move where a point starts and ends, when the split was off. Its download is cut there."""
        match = session.merge(match)
        find_rally(match, index)
        end = body.end_s if match.duration_s is None else min(body.end_s, match.duration_s)
        if end - body.start_s < 1.0:
            raise HTTPException(422, "The point must end at least a second after it starts")
        match.point_edits = {**(match.point_edits or {}), str(index): [round(body.start_s, 2), round(end, 2)]}
        session.commit()
        return match_out(match)

    @app.delete("/matches/{match_id}/points/{index}", dependencies=auth)
    def reset_point(index: int, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        match = session.merge(match)
        edits = {k: v for k, v in (match.point_edits or {}).items() if k != str(index)}
        match.point_edits = edits or None
        session.commit()
        return match_out(match)

    # -- clips cut from typed times -----------------------------------------

    @app.post("/matches/{match_id}/cuts", status_code=201, dependencies=auth)
    def add_cuts(body: CutsIn, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        """Cut each (start, end) of the full match into its own clip.

        The worker cuts them in the background, before any analysis waiting
        for it; each one's status goes from ``waiting`` to ``done``. They are
        kept with the match, apart from the analysis, so analysing again
        leaves them.
        """
        match = session.merge(match)
        if not _uploaded(match):
            raise HTTPException(409, "Upload the video first")
        try:
            spans = _cut_spans([(r.start_s, r.end_s) for r in body.ranges], match.duration_s)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        cuts = list(match.cuts or [])
        for (start, end), r in zip(spans, body.ranges):
            cuts.append({
                "id": new_id()[:12], "start_s": start, "end_s": end, "name": _clean_name(r.name),
                "status": "waiting", "error": None, "created_at": now().isoformat(),
            })
        match.cuts = cuts
        session.commit()
        return match_out(match)

    def find_cut(match: Match, cut_id: str) -> dict:
        found = next((c for c in match.cuts or [] if c["id"] == cut_id), None)
        if found is None:
            raise HTTPException(404, "No such clip")
        return found

    @app.get("/matches/{match_id}/cuts/{cut_id}/video", dependencies=auth)
    def cut_video(cut_id: str, match: Match = Depends(load_match)) -> FileResponse:
        path = storage.cut_path(match.id, find_cut(match, cut_id)["id"])
        if not path.exists():
            raise HTTPException(404, "This clip is still being cut")
        return FileResponse(path)

    @app.get("/matches/{match_id}/cuts/{cut_id}/original", dependencies=auth)
    def cut_original(cut_id: str, match: Match = Depends(load_match)) -> FileResponse:
        """The cut taken from the original video without re-encoding, at the camera's quality."""
        from padel_engine.clips import original_cut

        c = find_cut(match, cut_id)
        video = storage.video_path(match.id, match.video_ext)
        if not video.exists():
            raise HTTPException(404, "Video not uploaded yet")
        dest = storage.cuts_dir(match.id) / f"{c['id']}.original{match.video_ext}"
        if not dest.exists():
            original_cut(video, [(c["start_s"], c["end_s"])], dest)
        return FileResponse(dest, filename=f"{_cut_title(match.title, c)}{match.video_ext}")

    @app.delete("/matches/{match_id}/cuts/{cut_id}", dependencies=auth)
    def delete_cut(cut_id: str, match: Match = Depends(load_match), session: Session = session_dep) -> MatchOut:
        match = session.merge(match)
        gone = find_cut(match, cut_id)
        match.cuts = [c for c in match.cuts if c is not gone] or None
        session.commit()
        storage.delete_cut(match.id, gone["id"])
        return match_out(match)

    def queue_relabel(session: Session, match: Match) -> None:
        """Decide who is who again from the tags, after whatever is already queued or running.

        A queued job reads the latest tags when it starts, so one is enough.
        A run from before tags existed has no record of its track pieces:
        its tags wait for the next analysis.
        """
        running = any(j.status == "running" for j in match.jobs)
        pieces = (storage.run_dir(match.id) / "segments.json").exists()
        if match.calibration is None or any(j.status == "queued" for j in match.jobs):
            return
        if not running and not (match.status == "done" and pieces):
            return
        config = next((j.config for j in reversed(match.jobs) if j.kind == "analyze"), None)
        jobs.enqueue(session, match, config, kind="relabel")

    @app.get("/matches/{match_id}/players/{player}", dependencies=auth)
    def player(player: str, match: Match = Depends(load_match)) -> PlayerOut:
        if player not in PLAYER_IDS:
            raise HTTPException(404, f"Players are {', '.join(PLAYER_IDS)}")
        return _player_out(match, player, storage.run_dir(match.id))

    @app.get("/matches/{match_id}/report.md", dependencies=auth)
    def report_markdown(match: Match = Depends(load_match)) -> Response:
        from padel_engine.report import to_markdown
        from padel_engine.schemas import MatchReport

        f = storage.run_dir(match.id) / "report.json"
        if not f.exists():
            raise HTTPException(404, "No report yet: analyse the match with a calibration")
        report = MatchReport.model_validate_json(f.read_bytes())
        return Response(to_markdown(report, match.player_names or {}), media_type="text/markdown; charset=utf-8")

    @app.get("/people", dependencies=auth)
    def people(session: Session = session_dep) -> list[PersonOut]:
        counts: dict[str, list] = {}
        for match in session.scalars(select(Match)):
            for name in (match.player_names or {}).values():
                entry = counts.setdefault(name.casefold(), [name, 0])
                entry[1] += 1
        return [PersonOut(name=n, matches=c) for n, c in sorted(counts.values(), key=lambda e: e[0].casefold())]

    @app.get("/people/{name}", dependencies=auth)
    def person(name: str, session: Session = session_dep) -> list[PlayerOut]:
        """Everything about one person: each match they were named in, newest first."""
        key = " ".join(name.split()).casefold()
        found = []
        for match in session.scalars(select(Match).order_by(Match.created_at.desc())):
            for pid, given in sorted((match.player_names or {}).items()):
                if given.casefold() == key:
                    found.append(_player_out(match, pid, storage.run_dir(match.id)))
        if not found:
            raise HTTPException(404, f"Nobody called {name!r} in any match")
        return found

    @app.get("/matches/{match_id}/files/{rel:path}", dependencies=auth)
    def run_file(rel: str, request: Request, match: Match = Depends(load_match)) -> Response:
        path = storage.run_file(match.id, rel)
        if path is None:
            raise HTTPException(404, "No such output")
        if path.suffix == ".json" and "gzip" in request.headers.get("accept-encoding", ""):
            # A long match's overlay is megabytes of numbers; gzip makes it about 5x smaller.
            return Response(
                gzip.compress(path.read_bytes(), compresslevel=5),
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
            )
        return FileResponse(path)

    if settings.web_dir is not None:
        # Mounted last, so API routes win; html=True serves /match/ as match/index.html.
        app.mount("/", WebFiles(directory=settings.web_dir, html=True), name="web")
    return app


class WebFiles(StaticFiles):
    """The web app's static export, tolerant of how Next names its page data on Windows.

    The browser asks for `players/__next.players.__PAGE__.txt` when it moves between pages. A build made
    on Linux writes that file; a build made on Windows writes `players/__next.players/__PAGE__.txt`
    instead, and every page change then 404s. Either spelling is served.
    """

    def lookup_path(self, path: str):
        full_path, stat_result = super().lookup_path(path)
        if stat_result is None:
            alt = _next_data_alt(path)
            if alt is not None:
                return super().lookup_path(alt)
        return full_path, stat_result


def _next_data_alt(path: str) -> str | None:
    head, _, name = path.replace("\\", "/").rpartition("/")
    if not (name.startswith("__next.") and name.endswith(".txt")):
        return None
    parts = name[: -len(".txt")].split(".")[1:]
    if len(parts) < 2:
        return None
    alt = "__next." + "/".join(parts) + ".txt"
    return f"{head}/{alt}" if head else alt


def import_video(settings: Settings, src: Path, title: str | None = None, mode: str = "broadcast") -> Match:
    """Register a video already on this computer as a match, without uploading it.

    The file is hard-linked into the data folder when both are on the same
    drive (instant, no extra space; deleting the match leaves the original),
    and copied otherwise.
    """
    import os
    import shutil

    src = Path(src)
    ext = src.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise ValueError(f"Unsupported video type {ext}; use one of {sorted(ALLOWED_VIDEO_EXTS)}")
    if not src.is_file():
        raise FileNotFoundError(src)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db_url)
    db.create_all()
    storage = LocalStorage(settings.data_dir)
    with db.sessions() as session:
        size = src.stat().st_size
        match = Match(title=title or src.stem, video_ext=ext, video_size=size, status="uploading", mode=mode)
        session.add(match)
        session.commit()
        dest = storage.video_path(match.id, ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dest)
        except OSError:
            shutil.copy2(src, dest)
        match.video_received = size
        _finish_upload(match, dest, session)
        session.commit()
        session.refresh(match)
        session.expunge(match)
        return match


# -- helpers ------------------------------------------------------------------


def _check_size(size: int | None, settings: Settings) -> None:
    if size is not None and size > settings.max_upload_gb * 1024**3:
        raise HTTPException(413, f"Videos up to {settings.max_upload_gb:g} GB are accepted")


def _uploaded(match: Match) -> bool:
    return match.status not in ("created", "uploading")


def _finish_upload(match: Match, path: Path, session: Session | None = None) -> None:
    from padel_engine.video import probe

    match.status = "uploaded"
    try:
        match.duration_s = probe(path).duration_s
    except FileNotFoundError:
        match.status = "failed"
        match.error = "The uploaded file could not be opened as a video"
        return
    if session is not None:
        _reuse_same_video(session, match)


def _reuse_same_video(session: Session, match: Match) -> None:
    """The same video uploaded again keeps the court calibration and the player names given before.

    They are tied to the picture, so they fit a copy of the same file
    exactly (same size and length). Without this, a second upload is
    analysed without tracking until someone calibrates it again.
    """
    if not match.video_size or match.duration_s is None or match.calibration:
        return
    same = (
        session.query(Match)
        .filter(Match.id != match.id, Match.video_size == match.video_size, Match.calibration.isnot(None))
        .order_by(Match.created_at.desc())
        .all()
    )
    for other in same:
        if other.duration_s is not None and abs(other.duration_s - match.duration_s) < 0.5:
            match.calibration = other.calibration
            if other.tags and not match.tags:
                match.tags = [{**t, "applied": None, "player": None} for t in other.tags]  # not applied here yet
            if other.player_names and not match.player_names:
                match.player_names = dict(other.player_names)
            return


def _upload_status(match: Match) -> UploadStatus:
    return UploadStatus(received=match.video_received, total=match.video_size, complete=_uploaded(match))


POINT_END_PAD_S = 5.0  # the split tends to end a point early, so a point's download runs on this much longer


def _original_spans(
    clips: dict, report: dict, rel: str, point_edits: dict | None = None, duration_s: float | None = None,
) -> list[tuple[float, float]] | None:
    """Where in the match an output of clips.json or report.json comes from, as (start, end) spans.

    A point's clip runs ``POINT_END_PAD_S`` past the end found, unless its
    start and end were set by hand (``point_edits``), which are kept as set.
    """
    from padel_engine.report import reel_spans
    from padel_engine.schemas import PlayerMoment

    for p in report.get("players", []):
        for file, moments in ((p.get("reel"), p.get("highlights")), (p.get("winners_reel"), p.get("winning_shots"))):
            if file == rel and moments:
                return reel_spans([PlayerMoment.model_validate(m) for m in moments])
    if rel == clips.get("highlights"):
        return [(a, b) for a, b in clips.get("highlight_segments", [])]
    condensed = [(a, b) for a, b, *_ in clips.get("condensed_segments", [])]
    if rel == clips.get("condensed"):
        return condensed
    for c in clips.get("clips", []):
        if c["file"] == rel:
            return [(c["start_s"], c["end_s"])]
    for r in clips.get("rallies", []):
        if r.get("clip") == rel:  # points close together share one clip: the segment holding the first
            edit = (point_edits or {}).get(str(r["index"]))
            if edit:
                return [(float(edit[0]), float(edit[1]))]
            pad = (max(0.0, r["start_s"] - 2.0), r["end_s"] + 2.0)  # while live, before the segments are known
            a, b = next(((a, b) for a, b in condensed if a <= r["start_s"] <= b), pad)
            b += POINT_END_PAD_S
            return [(a, b if duration_s is None else min(b, duration_s))]
    return None


def _cut_spans(spans: list[tuple[float, float]], duration_s: float | None) -> list[tuple[float, float]]:
    """Check typed (start, end) times against the match, rounded to milliseconds.

    An end a moment past the video (a rounded-up length) is taken as its end.
    Raises ValueError saying which clip is wrong.
    """
    out = []
    for i, (start, end) in enumerate(spans, start=1):
        if duration_s is not None:
            if start >= duration_s:
                raise ValueError(f"Clip {i} starts after the video ends")
            if end > duration_s + 1.0:
                raise ValueError(f"Clip {i} ends after the video ends")
            end = min(end, duration_s)
        if end - start < 0.5:
            raise ValueError(f"Clip {i} must end at least half a second after it starts")
        out.append((round(start, 3), round(end, 3)))
    return out


def _cut_title(title: str, cut: dict) -> str:
    """'Sunday doubles - Great lob' or 'Sunday doubles 12-30 to 13-10': a file name for a cut."""
    def clock(s: float) -> str:
        m, sec = divmod(int(s), 60)
        return f"{m // 60}-{m % 60:02d}-{sec:02d}" if m >= 60 else f"{m}-{sec:02d}"

    what = cut.get("name") or f"{clock(cut['start_s'])} to {clock(cut['end_s'])}"
    return _file_title(f"{title} - {what}")


def _file_title(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "", title).strip() or "match"


def _new_tag(body: TagIn, name: str, applied: bool | None, not_player: bool = False) -> dict:
    tag = {
        "id": new_id()[:12], "time_s": round(body.time_s, 3), "x": round(body.x, 1), "y": round(body.y, 1),
        "name": name, "player": body.player, "applied": applied, "created_at": now().isoformat(),
    }
    return {**tag, "not_player": True} if not_player else tag


def _clean_name(name: str) -> str:
    return " ".join(name.split())[:60]


def _same_name(a: str, b: str) -> bool:
    return a.casefold() == b.casefold()


def _job_out(job: Job) -> JobOut:
    return JobOut(
        id=job.id, kind=job.kind, status=job.status, progress=job.progress, error=job.error,
        created_at=job.created_at, started_at=job.started_at, finished_at=job.finished_at,
    )


def _match_out(match: Match, run: Path | None = None) -> MatchOut:
    latest = match.jobs[-1] if match.jobs else None
    return MatchOut(
        id=match.id, title=match.title, created_at=match.created_at, status=match.status,
        video_size=match.video_size, video_received=match.video_received, duration_s=match.duration_s,
        calibrated=match.calibration is not None, camera_height_m=_camera_height(match.calibration),
        mode=mode_of(match),
        error=match.error, player_names=match.player_names or {},
        tags=[TagOut.model_validate(t) for t in match.tags or []],
        fixes=[FixOut.model_validate(f) for f in match.fixes or []],
        cuts=[CutOut.model_validate(c) for c in match.cuts or []],
        point_edits={k: tuple(v) for k, v in (match.point_edits or {}).items()},
        checks=[CheckOut.model_validate(c) for c in match.checks or []],
        job=_job_out(latest) if latest else None,
        live=_live(run) if run is not None and match.status != "done" else None,
    )


def _camera_height(calibration: dict | None) -> float | None:
    if not calibration:
        return None
    from padel_engine.calibration import Calibration, CalibrationError

    try:
        points = {n: (float(u), float(v)) for n, (u, v) in calibration["points"].items()}
        return Calibration.from_points(points, tuple(calibration["image_size"])).camera_height_m()
    except (CalibrationError, KeyError, TypeError, ValueError):
        return None


def _live(run: Path) -> LiveOut | None:
    """How far the results published during an analysis reach; None once it finished."""
    f = run / "live.json"
    if not f.exists():
        return None
    try:
        data = json.loads(f.read_bytes())
    except (OSError, ValueError):
        return None
    return None if data.get("done") else LiveOut(covered_s=data["covered_s"], duration_s=data["duration_s"])


def _player_out(match: Match, player: str, run: Path) -> PlayerOut:
    report = json.loads((run / "report.json").read_bytes()) if (run / "report.json").exists() else None
    shots = json.loads((run / "shots.json").read_bytes())["shots"] if (run / "shots.json").exists() else []
    mine = next((p for p in (report or {}).get("players", []) if p["player"] == player), None)
    return PlayerOut(
        match_id=match.id,
        match_title=match.title,
        match_date=match.created_at,
        player=player,
        name=(match.player_names or {}).get(player),
        team=mine["team"] if mine else None,
        report=mine,
        shots=[s for s in shots if s["player"] == player],
        reel=mine.get("reel") if mine else None,
        winners_reel=mine.get("winners_reel") if mine else None,
        shorts=[x for x in (report or {}).get("shorts", []) if x.get("player") == player],
    )


def serve() -> None:  # pragma: no cover - entry point
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Padel Buddy API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run("padel_api.main:create_app", factory=True, host=args.host, port=args.port, reload=args.reload)
