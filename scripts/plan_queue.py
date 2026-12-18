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
    ChannelItem,
    TelegramBotClient,
    TelegramIOError,
    download_from_gdrive_fallback,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gemi-agent.queue")


def _find_asset(
    items: list[ChannelItem],
    *,
    filename: str | None = None,
    hashtag: str | None = None,
) -> ChannelItem | None:
    for item in reversed(items):
        if filename and item.file_name and item.file_name.lower() == filename.lower():
            return item
        if hashtag and hashtag.lower() in f"{item.caption} {item.text}".lower():
            return item
    return None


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
    client: TelegramBotClient,
    work_dir: Path,
) -> list[dict[str, Any]]:
    plans: list[dict[str, Any]] = []
    for item in data_items:
        # Either attached .json document or inline JSON message containing "job_id"
        if item.file_id and item.file_name and item.file_name.lower().endswith(".json"):
            local = work_dir / "plans" / f"{item.message_id}_{item.file_name}"
            client.download_file(item.file_id, local)
            plans.append(_load_local_plan(local))
        elif item.text.strip().startswith("{") and '"job_id"' in item.text:
            try:
                plans.append(json.loads(item.text))
            except json.JSONDecodeError as exc:
                raise PlanValidationError(
                    f"Malformed inline JSON plan in message_id={item.message_id}: {exc}",
                    error_code="ERR_INLINE_JSON_PARSE",
                ) from exc
    return plans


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
) -> dict[str, Any]:
    job_id = str(plan.get("job_id", "unknown_job"))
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
        drive_id = src.get("drive_file_id")
        dest = inputs_dir / (raw_name or f"source_{idx}.mp4")

        matched = _find_asset(raw_items, filename=raw_name) if raw_name else None
        if matched and matched.file_id:
            logger.info("[%s] Downloading source[%d] from RAW_CHANNEL_ID: %s", job_id, idx, matched.file_name)
            client.download_file(matched.file_id, dest)
        elif drive_id:
            logger.info("[%s] Downloading source[%d] from Google Drive fallback: %s", job_id, idx, drive_id)
            download_from_gdrive_fallback(drive_id, dest, settings.google_service_account_json)
        else:
            raise TelegramIOError(
                f"Source[{idx}] not found in RAW_CHANNEL_ID (raw_filename={raw_name!r}) "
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
    client.download_file(matched_song.file_id, song_dest)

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
    client.send_video(settings.output_channel_id, output_mp4, caption=caption)
    client.send_document(settings.output_channel_id, qa_json, caption=f"QA JSON: {job_id}")
    client.send_document(settings.output_channel_id, qa_txt, caption=f"QA TXT: {job_id}")
    _post_state_marker(client, settings, job_id, plan["history_key"], status="ok")
    return qa_report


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

    try:
        updates = client.fetch_channel_posts(limit=100)
        raw_items = client.list_items_for_channel(settings.raw_channel_id, updates)
        data_items = client.list_items_for_channel(settings.data_channel_id, updates)
        music_items = (
            client.list_items_for_channel(settings.music_channel_id, updates)
            if settings.music_channel_id
            else []
        )
    except Exception as exc:
        err_code = getattr(exc, "error_code", "ERR_TG_POLL")
        logger.error("[%s] Failed to fetch Telegram channel updates: %s", err_code, exc)
        client.send_alert(settings.alert_chat_id, "queue_poll", err_code, str(exc))
        return 1

    if args.plan_file is not None:
        try:
            plans = [_load_local_plan(args.plan_file)]
        except PlanValidationError as exc:
            logger.error("[%s] %s", exc.error_code, exc)
            client.send_alert(settings.alert_chat_id, args.plan_file.stem, exc.error_code, str(exc))
            return 1
    else:
        try:
            plans = _discover_plans_from_data_channel(data_items, client, settings.work_dir)
        except PlanValidationError as exc:
            logger.error("[%s] %s", exc.error_code, exc)
            client.send_alert(settings.alert_chat_id, "plan_discovery", exc.error_code, str(exc))
            return 1

    completed_keys = _collect_completed_history_keys(data_items)
    pending = [p for p in plans if p.get("history_key") not in completed_keys][: settings.max_jobs_per_run]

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
