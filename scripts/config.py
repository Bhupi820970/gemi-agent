"""Environment-driven configuration loader (zero hardcoded secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "plan_v2.schema.json"
SONGS_CATALOG_PATH = REPO_ROOT / "config" / "songs.json"


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    raw_channel_id: str
    data_channel_id: str
    output_channel_id: str
    music_channel_id: str | None
    alert_chat_id: str
    gdrive_raw_folder_id: str | None
    google_service_account_json: str | None
    render_width: int
    render_height: int
    render_fps: int
    slowmo_mode: str
    whisper_model: str
    whisper_compute_type: str
    whisper_beam_size: int
    max_jobs_per_run: int
    strict_exit_on_failure: bool
    work_dir: Path
    # Optional dedicated userbot (MTProto) login for this repo only.
    tg_session: str | None = None
    tg_api_id: int | None = None
    tg_api_hash: str | None = None


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable: {name}. "
            "Configure it in GitHub Secrets or your local .env file."
        )
    return value


def _to_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(require_telegram: bool = True) -> Settings:
    load_dotenv()

    if require_telegram:
        bot_token = _require_env("TELEGRAM_BOT_TOKEN")
        raw_ch = _require_env("RAW_CHANNEL_ID")
        data_ch = _require_env("DATA_CHANNEL_ID")
        out_ch = _require_env("OUTPUT_CHANNEL_ID")
    else:
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        raw_ch = os.getenv("RAW_CHANNEL_ID", "").strip()
        data_ch = os.getenv("DATA_CHANNEL_ID", "").strip()
        out_ch = os.getenv("OUTPUT_CHANNEL_ID", "").strip()

    music_ch = os.getenv("MUSIC_CHANNEL_ID", "").strip() or None
    alert_chat = os.getenv("ALERT_CHAT_ID", "").strip() or out_ch
    gdrive_folder = os.getenv("GDRIVE_RAW_FOLDER_ID", "").strip() or None
    sa_json = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip() or None

    slowmo = os.getenv("SLOWMO_MODE", "cut").strip().lower()
    if slowmo not in {"cut", "blend"}:
        raise ValueError(f"Unsupported SLOWMO_MODE={slowmo!r}; expected 'cut' or 'blend'.")

    fps = int(os.getenv("RENDER_FPS", "30"))
    if fps not in {24, 30, 60}:
        raise ValueError(f"Unsupported RENDER_FPS={fps}; expected 24, 30, or 60.")

    tg_session = os.getenv("TG_SESSION", "").strip() or None
    tg_api_hash = os.getenv("TG_API_HASH", "").strip() or None
    tg_api_id_raw = os.getenv("TG_API_ID", "").strip()
    tg_api_id: int | None = None
    if tg_api_id_raw:
        try:
            tg_api_id = int(tg_api_id_raw)
        except ValueError:
            # Never echo the value; just disable the userbot path.
            import logging

            logging.getLogger("gemi-agent.config").warning(
                "TG_API_ID is set but is not an integer; userbot disabled, falling back to Bot API."
            )

    work_dir = Path(os.getenv("WORK_DIR", "./work")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        telegram_bot_token=bot_token,
        raw_channel_id=raw_ch,
        data_channel_id=data_ch,
        output_channel_id=out_ch,
        music_channel_id=music_ch,
        alert_chat_id=alert_chat,
        gdrive_raw_folder_id=gdrive_folder,
        google_service_account_json=sa_json,
        render_width=int(os.getenv("RENDER_WIDTH", "1080")),
        render_height=int(os.getenv("RENDER_HEIGHT", "1920")),
        render_fps=fps,
        slowmo_mode=slowmo,
        whisper_model=os.getenv("WHISPER_MODEL", "base.en").strip(),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip(),
        whisper_beam_size=int(os.getenv("WHISPER_BEAM_SIZE", "1")),
        max_jobs_per_run=max(1, int(os.getenv("MAX_JOBS_PER_RUN", "2"))),
        strict_exit_on_failure=_to_bool(os.getenv("STRICT_EXIT_ON_FAILURE"), default=True),
        work_dir=work_dir,
        tg_session=tg_session,
        tg_api_id=tg_api_id,
        tg_api_hash=tg_api_hash,
    )
