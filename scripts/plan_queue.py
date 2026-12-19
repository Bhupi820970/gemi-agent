"""gemi-agent queue runner for the 3-channel Telegram Bot API pipeline.

Strict failure semantics:
- No silently swallowed errors.
- Logs exact error code + details.
- Posts a clear failure alert to Telegram.
- Exits non-zero when critical or all jobs fail so GitHub Actions turns red honestly.
"""

from __future__ import annotations

import argparse
import json
import re
import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.config import Settings, load_settings
from scripts.render_fast import RenderError, render_plan
from scripts.schema_validator import PlanValidationError, validate_plan
from scripts.tg_io import (
    MAX_BOT_UPLOAD_BYTES,
    ChannelItem,
    TelegramBotClient,
    TelegramIOError,
    TelethonUserbotClient,
    download_from_gdrive_fallback,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gemi-agent.queue")


_VIDEO_EXTS = (".mkv", ".mp4", ".mov", ".webm", ".avi", ".m4v", ".ts")
_SEP_RE = re.compile(r"[_\.\-:/\\|\[\](){},+]+|\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Filler words that carry no identity when matching a title.
_STOP_TOKENS = {"the", "a", "an", "of", "and"}


def _normalize_tokens(text: str | None) -> list[str]:
    """Lowercase, turn separators (_, ., -, :, /) into spaces, keep alphanumeric words."""
    if not text:
        return []
    spaced = _SEP_RE.sub(" ", str(text).lower())
    return _TOKEN_RE.findall(spaced)


def _is_video_item(item: ChannelItem) -> bool:
    if item.mime_type and item.mime_type.lower().startswith("video/"):
        return True
    return bool(item.file_name and item.file_name.lower().endswith(_VIDEO_EXTS))


def _hashtag_in(hashtag: str, text: str) -> bool:
    # Whole-tag match so #song_m2 does not match #song_m21.
    return re.search(re.escape(hashtag.lower()) + r"(?![a-z0-9_])", text.lower()) is not None


def _find_asset(
    items: list[ChannelItem],
    *,
    filename: str | None = None,
    hashtag: str | None = None,
) -> ChannelItem | None:
    for item in reversed(items):
        if filename and item.file_name and item.file_name.lower() == filename.lower():
            return item
        if hashtag and _hashtag_in(hashtag, f"{item.caption} {item.text}"):
            return item
    return None


def _find_raw_source(
    items: list[ChannelItem],
    *,
    raw_filename: str | None = None,
    search_query: str | None = None,
) -> ChannelItem | None:
    """Find a raw movie/clip in RAW_CHANNEL_ID.

    Order: exact raw_filename -> case-insensitive substring raw_filename ->
    search_query token overlap (>= 75% of significant query tokens, all tokens
    preferred; video files preferred; newest wins ties).
    """
    if raw_filename:
        for item in reversed(items):
            if item.file_id and item.file_name and item.file_name.lower() == raw_filename.lower():
                return item
        for item in reversed(items):
            if item.file_id and item.file_name and raw_filename.lower() in item.file_name.lower():
                return item

    if not search_query:
        return None

    query_tokens = [t for t in _normalize_tokens(search_query) if t not in _STOP_TOKENS]
    if not query_tokens:
        return None
    query_set = set(query_tokens)

    best: ChannelItem | None = None
    best_score: tuple[int, float, int] | None = None
    # reversed() = newest first; enumerate keeps newest earlier so ties prefer newest.
    for pos, item in enumerate(reversed(items)):
        if not item.file_id or not item.file_name:
            continue
        is_video = _is_video_item(item)
        if not is_video and item.file_name.lower().endswith(".json"):
            continue
        haystack = set(_normalize_tokens(f"{item.file_name or ''} {item.caption} {item.text}"))
        overlap = len(query_set & haystack) / len(query_set)
        if overlap < 0.75:
            continue
        score = (1 if is_video else 0, overlap, -pos)
        if best_score is None or score > best_score:
            best, best_score = item, score
    return best


def _write_qa_files(qa_report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    job_id = qa_report["job_id"]
    qa_json = out_dir / f"{job_id}_qa.json"
    qa_txt = out_dir / f"{job_id}_qa.txt"
    qa_json.write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"gemi-agent QA Report — {qa_report['job_id']}",
        f"Title: {qa_report['title']} ({qa_report['content_type']})",
        f"Mode: {qa_report['mode']} | language_free: {qa_report['language_free']}",
        f"Canvas: {qa_report['canvas']} | slowmo_mode: {qa_report['slowmo_mode']}",
        f"Duration: {qa_report['final_duration_sec']}s | Size: {qa_report['output_size_mb']} MB",
        f"Song: {qa_report['song_id']} (offset {qa_report['music_start_offset_sec']}s)",
        f"Audio dB honored: dialogue={qa_report['dialogue_vol_db_applied']} dB | montage={qa_report['montage_vol_db_applied']} dB",
        f"Captions: {qa_report['caption_style']} ({qa_report['caption_words_aligned']} aligned words)",
        f"Render time: {qa_report['render_elapsed_sec']}s",
        f"Status: {qa_report['status']}",
    ]
    qa_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return qa_json, qa_txt


def _load_local_plan(plan_file: Path) -> dict[str, Any]:
    try:
        return json.loads(plan_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PlanValidationError(f"Malformed JSON in {plan_file}: {exc}", error_code="ERR_JSON_PARSE") from exc


def _discover_plans_from_data_channel(
    data_items: list[ChannelItem],
    media: "MediaFetcher",
    work_dir: Path,
    message_ids: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    plans: list[dict[str, Any]] = []
    for item in data_items:
        # Either attached .json document or inline JSON message containing "job_id"
        plan: dict[str, Any] | None = None
        if item.file_id and item.file_name and item.file_name.lower().endswith(".json"):
            local = work_dir / "plans" / f"{item.message_id}_{item.file_name}"
            media.download_item(item, local)
            plan = _load_local_plan(local)
        elif item.text.strip().startswith("{") and '"job_id"' in item.text:
            try:
                plan = json.loads(item.text)
            except json.JSONDecodeError as exc:
                raise PlanValidationError(
                    f"Malformed inline JSON plan in message_id={item.message_id}: {exc}",
                    error_code="ERR_INLINE_JSON_PARSE",
                ) from exc
        if isinstance(plan, dict):
            plans.append(plan)
            if message_ids is not None:
                message_ids[id(plan)] = item.message_id
    return plans


def _parse_state_marker(text: str) -> dict[str, Any] | None:
    """Parse '#state_failed job:<id> key:<key>\n{json}' markers posted by this pipeline."""
    if "#state_failed" not in text and "#state_done" not in text:
        return None
    info: dict[str, Any] = {"failed": "#state_failed" in text}
    for token in text.split():
        if token.startswith("job:"):
            info["job_id"] = token[4:].strip()
        elif token.startswith("key:"):
            info["history_key"] = token[4:].strip()
        elif token.startswith("msg_id:"):
            info["msg_id"] = token[7:].strip()
    brace = text.find("{")
    if brace != -1:
        try:
            payload = json.loads(text[brace:])
            if isinstance(payload, dict):
                for k in ("job_id", "history_key", "error_code", "msg_id", "status"):
                    if payload.get(k) is not None and k not in info:
                        info[k] = payload[k]
                if payload.get("error_code") is not None:
                    info["error_code"] = payload["error_code"]
        except json.JSONDecodeError:
            pass
    if "error_code" not in info:
        m = re.search(r"ERR_[A-Z0-9_]+", text)
        if m:
            info["error_code"] = m.group(0)
    return info


def _collect_schema_invalid_failures(data_items: list[ChannelItem]) -> tuple[set[str], set[str]]:
    """Return (job_ids, msg_ids) of plans already recorded as failed with ERR_SCHEMA_INVALID.

    Only permanent schema failures are collected. Runtime failures such as
    ERR_RAW_SOURCE_MISSING or ERR_SONG_MISSING are NOT included so they retry.
    """
    jobs: set[str] = set()
    msgs: set[str] = set()
    for item in data_items:
        info = _parse_state_marker(f"{item.caption} {item.text}")
        if not info or not info.get("failed"):
            continue
        if info.get("error_code") != "ERR_SCHEMA_INVALID":
            continue
        if info.get("job_id"):
            jobs.add(str(info["job_id"]))
        if info.get("msg_id") is not None:
            msgs.add(str(info["msg_id"]))
    return jobs, msgs


def _is_recorded_schema_invalid(
    plan: dict[str, Any],
    failed_jobs: set[str],
    failed_msgs: set[str],
    source_msg_id: int | None = None,
) -> bool:
    job_id = plan.get("job_id")
    if job_id is not None and str(job_id) in failed_jobs:
        return True
    return source_msg_id is not None and str(source_msg_id) in failed_msgs


class MediaFetcher:
    """Downloads channel media via the userbot when available, else via Bot API."""

    def __init__(self, bot: TelegramBotClient, userbot: TelethonUserbotClient | None = None) -> None:
        self.bot = bot
        self.userbot = userbot

    def download_item(self, item: ChannelItem, dest: Path) -> Path:
        if not item.file_id:
            raise TelegramIOError(
                f"Message {item.message_id} has no downloadable file.",
                error_code="ERR_NO_FILE",
            )
        if self.userbot is not None:
            logger.info(
                "Downloading message %s from channel %s via userbot (%s, %s bytes).",
                item.message_id, item.chat_id, item.file_name, item.file_size,
            )
            return self.userbot.download_message_media(item.chat_id, item.message_id, dest)
        if item.file_size and item.file_size > 20 * 1024 * 1024:
            raise TelegramIOError(
                f"{item.file_name} is {item.file_size} bytes; Bot API cannot download files over 20 MB "
                "and the gemi-agent userbot (TG_SESSION/TG_API_ID/TG_API_HASH) is not configured.",
                error_code="ERR_TG_FILE_TOO_LARGE",
            )
        return self.bot.download_file(item.file_id, dest)


def _collect_completed_history_keys(data_items: list[ChannelItem]) -> set[str]:
    completed: set[str] = set()
    for item in data_items:
        text = f"{item.caption} {item.text}"
        if "#state_done" in text:
            for token in text.split():
                if token.startswith("key:"):
                    completed.add(token.split("key:", 1)[1].strip())
    return completed


def _post_state_marker(
    client: TelegramBotClient,
    settings: Settings,
    job_id: str,
    history_key: str,
    status: str,
    error_code: str | None = None,
) -> None:
    payload = {
        "job_id": job_id,
        "history_key": history_key,
        "status": status,
        "error_code": error_code,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    tag = "#state_done" if status == "ok" else "#state_failed"
    client.send_message(
        settings.data_channel_id,
        f"{tag} job:{job_id} key:{history_key}\n{json.dumps(payload)}",
    )


def _process_single_plan(
    plan: dict[str, Any],
    settings: Settings,
    client: TelegramBotClient,
    raw_items: list[ChannelItem],
    data_items: list[ChannelItem],
    music_items: list[ChannelItem],
    *,
    dry_run: bool = False,
    media: MediaFetcher | None = None,
    userbot: TelethonUserbotClient | None = None,
) -> dict[str, Any]:
    job_id = str(plan.get("job_id", "unknown_job"))
    if media is None:
        media = MediaFetcher(client, userbot)
    warnings = validate_plan(plan)
    for w in warnings:
        logger.warning("[%s] Schema warning: %s", job_id, w)

    if dry_run:
        logger.info("[%s] Dry run passed schema validation (%d warnings).", job_id, len(warnings))
        return {"job_id": job_id, "status": "dry_run_ok", "warnings": warnings}

    job_dir = settings.work_dir / job_id
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    # Resolve source clips from RAW_CHANNEL_ID (or optional Drive fallback)
    source_paths: list[Path] = []
    for idx, src in enumerate(plan["sources"]):
        raw_name = src.get("raw_filename")
        search_query = src.get("search_query")
        drive_id = src.get("drive_file_id")

        matched = _find_raw_source(raw_items, raw_filename=raw_name, search_query=search_query)
        if matched and matched.file_id:
            dest = inputs_dir / (matched.file_name or raw_name or f"source_{idx}.mp4")
            logger.info(
                "[%s] Downloading source[%d] from RAW_CHANNEL_ID: %s (message %s, matched by %s)",
                job_id, idx, matched.file_name, matched.message_id,
                "raw_filename" if raw_name else "search_query",
            )
            media.download_item(matched, dest)
        elif drive_id:
            dest = inputs_dir / (raw_name or f"source_{idx}.mp4")
            logger.info("[%s] Downloading source[%d] from Google Drive fallback: %s", job_id, idx, drive_id)
            download_from_gdrive_fallback(drive_id, dest, settings.google_service_account_json)
        else:
            raise TelegramIOError(
                f"Source[{idx}] not found in RAW_CHANNEL_ID (raw_filename={raw_name!r}, "
                f"search_query={search_query!r}; {len(raw_items)} RAW items checked) "
                "and no drive_file_id fallback was provided.",
                error_code="ERR_RAW_SOURCE_MISSING",
            )
        source_paths.append(dest)

    # Resolve song file from MUSIC_CHANNEL_ID (if set) or DATA_CHANNEL_ID (#song_mXX tag)
    song_id = plan["audio"]["song_id"]
    song_filename = plan["audio"].get("song_filename")
    song_tag = f"#song_{song_id}"
    pool = music_items if settings.music_channel_id else data_items
    matched_song = _find_asset(pool, filename=song_filename, hashtag=song_tag)
    if not matched_song and settings.music_channel_id:
        # Secondary check inside DATA_CHANNEL_ID
        matched_song = _find_asset(data_items, filename=song_filename, hashtag=song_tag)
    if not matched_song or not matched_song.file_id:
        raise TelegramIOError(
            f"Song '{song_id}' (tag {song_tag}, file={song_filename!r}) not found in "
            f"{'MUSIC_CHANNEL_ID or ' if settings.music_channel_id else ''}DATA_CHANNEL_ID.",
            error_code="ERR_SONG_MISSING",
        )
    song_dest = inputs_dir / (matched_song.file_name or f"{song_id}.mp3")
    logger.info("[%s] Downloading song %s (%s, message %s).", job_id, song_id, matched_song.file_name, matched_song.message_id)
    media.download_item(matched_song, song_dest)

    output_mp4 = job_dir / f"{job_id}_final.mp4"
    qa_report = render_plan(
        plan,
        source_paths,
        song_dest,
        settings.work_dir,
        output_mp4,
        default_width=settings.render_width,
        default_height=settings.render_height,
        default_fps=settings.render_fps,
        default_slowmo_mode=settings.slowmo_mode,
        whisper_model=settings.whisper_model,
        whisper_compute_type=settings.whisper_compute_type,
        whisper_beam_size=settings.whisper_beam_size,
    )
    qa_report["warnings"] = warnings
    qa_json, qa_txt = _write_qa_files(qa_report, job_dir)

    caption = (
        f"{plan['title']} [{job_id}]\n"
        f"{qa_report['canvas']} | {qa_report['final_duration_sec']}s | "
        f"song:{song_id} | dlg:{qa_report['dialogue_vol_db_applied']}dB"
    )
    _upload_output_video(client, userbot, settings.output_channel_id, output_mp4, caption)
    client.send_document(settings.output_channel_id, qa_json, caption=f"QA JSON: {job_id}")
    client.send_document(settings.output_channel_id, qa_txt, caption=f"QA TXT: {job_id}")
    _post_state_marker(client, settings, job_id, plan["history_key"], status="ok")
    return qa_report


def _upload_output_video(
    client: TelegramBotClient,
    userbot: TelethonUserbotClient | None,
    channel_id: str,
    video_path: Path,
    caption: str,
) -> None:
    size = video_path.stat().st_size
    if userbot is not None and size > MAX_BOT_UPLOAD_BYTES:
        logger.info("Output %.1f MB exceeds Bot API upload limit; uploading via userbot.", size / 1e6)
        userbot.upload_video(channel_id, video_path, caption)
        return
    try:
        client.send_video(channel_id, video_path, caption=caption)
    except TelegramIOError as exc:
        if userbot is None:
            raise
        logger.warning("Bot API sendVideo failed (%s); retrying upload via userbot.", exc.error_code)
        userbot.upload_video(channel_id, video_path, caption)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run gemi-agent 3-channel Telegram edit queue.")
    parser.add_argument("--plan-file", type=Path, default=None, help="Run a single local JSON plan file.")
    parser.add_argument("--dry-run", action="store_true", help="Validate plans only; skip download/render/upload.")
    parser.add_argument("--fps", type=int, choices=[24, 30, 60], default=None, help="Override output FPS.")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(require_telegram=not (args.dry_run and args.plan_file is not None))
    except Exception as exc:
        logger.error("Configuration error [ERR_CONFIG]: %s", exc)
        return 2

    if args.fps is not None:
        settings = Settings(**{**settings.__dict__, "render_fps": args.fps})

    # Fast local dry-run without Telegram credentials
    if args.dry_run and args.plan_file is not None:
        try:
            plan = _load_local_plan(args.plan_file)
            warnings = validate_plan(plan)
            logger.info("DRY RUN OK for %s (%d warnings).", plan["job_id"], len(warnings))
            for w in warnings:
                logger.warning("  - %s", w)
            return 0
        except PlanValidationError as exc:
            logger.error("[%s] %s", exc.error_code, exc)
            return 1

    client = TelegramBotClient(settings.telegram_bot_token)
    userbot: TelethonUserbotClient | None = None
    if settings.tg_session and settings.tg_api_id and settings.tg_api_hash:
        try:
            userbot = TelethonUserbotClient(settings.tg_session, settings.tg_api_id, settings.tg_api_hash)
            userbot.connect()
            logger.info("Using gemi-agent userbot for channel history and media downloads.")
        except Exception as exc:  # noqa: BLE001
            err_code = getattr(exc, "error_code", "ERR_USERBOT_CONNECT")
            logger.error("[%s] Userbot unavailable: %s", err_code, exc)
            client.send_alert(settings.alert_chat_id, "queue_userbot", err_code, str(exc))
            if userbot is not None:
                userbot.close()
            return 1
    else:
        logger.warning(
            "TG_SESSION/TG_API_ID/TG_API_HASH not fully set; falling back to Bot API getUpdates "
            "(misses bot-posted files and cannot download files over 20 MB)."
        )
    media = MediaFetcher(client, userbot)

    try:
        return _run_queue(args, settings, client, userbot, media)
    finally:
        if userbot is not None:
            userbot.close()


def _run_queue(
    args: argparse.Namespace,
    settings: Settings,
    client: TelegramBotClient,
    userbot: TelethonUserbotClient | None,
    media: MediaFetcher,
) -> int:
    try:
        if userbot is not None:
            raw_items = userbot.list_channel_items(settings.raw_channel_id)
            data_items = userbot.list_channel_items(settings.data_channel_id)
            music_items = (
                userbot.list_channel_items(settings.music_channel_id)
                if settings.music_channel_id
                else []
            )
        else:
            updates = client.fetch_channel_posts(limit=100)
            raw_items = client.list_items_for_channel(settings.raw_channel_id, updates)
            data_items = client.list_items_for_channel(settings.data_channel_id, updates)
            music_items = (
                client.list_items_for_channel(settings.music_channel_id, updates)
                if settings.music_channel_id
                else []
            )
        logger.info(
            "Channel items: raw=%d data=%d music=%d",
            len(raw_items), len(data_items), len(music_items),
        )
    except Exception as exc:
        err_code = getattr(exc, "error_code", "ERR_TG_POLL")
        logger.error("[%s] Failed to fetch Telegram channel updates: %s", err_code, exc)
        client.send_alert(settings.alert_chat_id, "queue_poll", err_code, str(exc))
        return 1

    plan_msg_ids: dict[int, int] = {}
    if args.plan_file is not None:
        try:
            plans = [_load_local_plan(args.plan_file)]
        except PlanValidationError as exc:
            logger.error("[%s] %s", exc.error_code, exc)
            client.send_alert(settings.alert_chat_id, args.plan_file.stem, exc.error_code, str(exc))
            return 1
    else:
        try:
            plans = _discover_plans_from_data_channel(data_items, media, settings.work_dir, plan_msg_ids)
        except (PlanValidationError, TelegramIOError) as exc:
            logger.error("[%s] %s", exc.error_code, exc)
            client.send_alert(settings.alert_chat_id, "plan_discovery", exc.error_code, str(exc))
            return 1

    completed_keys = _collect_completed_history_keys(data_items)
    schema_failed_jobs, schema_failed_msgs = _collect_schema_invalid_failures(data_items)
    pending: list[dict[str, Any]] = []
    for p in plans:
        if p.get("history_key") in completed_keys:
            continue
        if _is_recorded_schema_invalid(p, schema_failed_jobs, schema_failed_msgs, plan_msg_ids.get(id(p))):
            logger.warning(
                "[%s] Skipping plan: already recorded as #state_failed with ERR_SCHEMA_INVALID "
                "(permanent old/invalid format).",
                p.get("job_id", "unknown_job"),
            )
            continue
        pending.append(p)
    pending = pending[: settings.max_jobs_per_run]

    if not pending:
        logger.info("No pending edit plans found in queue.")
        return 0

    succeeded = 0
    failed = 0
    for plan in pending:
        job_id = str(plan.get("job_id", "unknown_job"))
        history_key = str(plan.get("history_key", "unknown_key"))
        try:
            _process_single_plan(
                plan,
                settings,
                client,
                raw_items,
                data_items,
                music_items,
                dry_run=args.dry_run,
                media=media,
                userbot=userbot,
            )
            succeeded += 1
            logger.info("[%s] Job completed successfully.", job_id)
        except (PlanValidationError, RenderError, TelegramIOError) as exc:
            failed += 1
            logger.error("[%s] [%s] %s", job_id, exc.error_code, exc)
            if not args.dry_run:
                _post_state_marker(client, settings, job_id, history_key, status="failed", error_code=exc.error_code)
            client.send_alert(settings.alert_chat_id, job_id, exc.error_code, str(exc))
        except Exception as exc:  # noqa: BLE001
            failed += 1
            tb = traceback.format_exc(limit=5)
            logger.error("[%s] [ERR_UNEXPECTED] %s\n%s", job_id, exc, tb)
            if not args.dry_run:
                _post_state_marker(client, settings, job_id, history_key, status="failed", error_code="ERR_UNEXPECTED")
            client.send_alert(settings.alert_chat_id, job_id, "ERR_UNEXPECTED", f"{exc}\n{tb}")

    logger.info("Queue run finished: succeeded=%d failed=%d", succeeded, failed)
    if failed > 0 and (settings.strict_exit_on_failure or succeeded == 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
