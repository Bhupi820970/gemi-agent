"""Legitimate Bot API-only 3-channel Telegram I/O + optional Drive fallback.

NO userbot, NO MTProto session, NO auto-filter bot scraping.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger("gemi-agent.tg_io")

BOT_API_BASE = "https://api.telegram.org/bot{token}/{method}"
BOT_FILE_BASE = "https://api.telegram.org/file/bot{token}/{file_path}"
MAX_BOT_DOWNLOAD_BYTES = 20 * 1024 * 1024  # Standard Telegram Bot API limit (20 MB)


class TelegramIOError(RuntimeError):
    """Raised on Telegram Bot API errors with explicit error code."""

    def __init__(self, message: str, error_code: str = "ERR_TELEGRAM_API") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass
class ChannelItem:
    message_id: int
    chat_id: str
    caption: str
    text: str
    file_id: str | None
    file_name: str | None
    file_size: int | None
    mime_type: str | None


class TelegramBotClient:
    """Minimal, explicit Telegram Bot API client for RAW, DATA, MUSIC, and OUTPUT channels."""

    def __init__(self, token: str, timeout: int = 60) -> None:
        if not token:
            raise TelegramIOError("TELEGRAM_BOT_TOKEN is empty.", error_code="ERR_NO_TOKEN")
        self.token = token
        self.timeout = timeout
        self.session = requests.Session()

    def _call(
        self,
        method: str,
        *,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> Any:
        url = BOT_API_BASE.format(token=self.token, method=method)
        resp = self.session.post(url, data=data, files=files, timeout=self.timeout)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise TelegramIOError(
                f"Telegram API {method} returned non-JSON HTTP {resp.status_code}: {resp.text[:300]}",
                error_code=f"ERR_TG_HTTP_{resp.status_code}",
            ) from exc

        if not payload.get("ok"):
            desc = payload.get("description", "Unknown Telegram error")
            code = payload.get("error_code", resp.status_code)
            raise TelegramIOError(
                f"Telegram API {method} failed ({code}): {desc}",
                error_code=f"ERR_TG_{code}",
            )
        return payload.get("result")

    def fetch_channel_posts(self, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch recent channel_post updates via Bot API getUpdates."""
        result = self._call(
            "getUpdates",
            data={
                "limit": str(min(limit, 100)),
                "allowed_updates": json.dumps(["channel_post", "edited_channel_post"]),
            },
        )
        return list(result or [])

    def list_items_for_channel(self, channel_id: str, updates: list[dict[str, Any]]) -> list[ChannelItem]:
        target = str(channel_id).strip()
        items: list[ChannelItem] = []
        for upd in updates:
            post = upd.get("channel_post") or upd.get("edited_channel_post")
            if not post:
                continue
            chat_id = str(post.get("chat", {}).get("id", ""))
            if chat_id != target:
                continue

            file_id = None
            file_name = None
            file_size = None
            mime_type = None
            for media_key in ("document", "video", "audio"):
                media = post.get(media_key)
                if isinstance(media, dict):
                    file_id = media.get("file_id")
                    file_name = media.get("file_name")
                    file_size = media.get("file_size")
                    mime_type = media.get("mime_type")
                    break

            items.append(
                ChannelItem(
                    message_id=int(post["message_id"]),
                    chat_id=chat_id,
                    caption=post.get("caption", "") or "",
                    text=post.get("text", "") or "",
                    file_id=file_id,
                    file_name=file_name,
                    file_size=file_size,
                    mime_type=mime_type,
                )
            )
        return items

    def download_file(self, file_id: str, dest: Path) -> Path:
        """Download a file by Bot API file_id (enforces 20 MB limit clearly)."""
        info = self._call("getFile", data={"file_id": file_id})
        file_size = info.get("file_size") or 0
        if file_size > MAX_BOT_DOWNLOAD_BYTES:
            raise TelegramIOError(
                f"File exceeds Telegram Bot API 20 MB download limit ({file_size} bytes). "
                "Upload large raw clips to GDRIVE_RAW_FOLDER_ID and set source.drive_file_id.",
                error_code="ERR_TG_FILE_TOO_LARGE",
            )
        file_path = info.get("file_path")
        if not file_path:
            raise TelegramIOError("getFile returned no file_path.", error_code="ERR_TG_NO_PATH")

        dl_url = BOT_FILE_BASE.format(token=self.token, file_path=file_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.session.get(dl_url, stream=True, timeout=self.timeout) as resp:
            if resp.status_code != 200:
                raise TelegramIOError(
                    f"File download failed with HTTP {resp.status_code}.",
                    error_code=f"ERR_TG_DL_{resp.status_code}",
                )
            with dest.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 64):
                    if chunk:
                        fh.write(chunk)
        return dest

    def send_message(self, chat_id: str, text: str) -> dict[str, Any]:
        # Telegram text limit is 4096 chars
        return self._call(
            "sendMessage",
            data={
                "chat_id": str(chat_id),
                "text": text[:4090],
                "disable_web_page_preview": "true",
            },
        )

    def send_document(self, chat_id: str, file_path: Path, caption: str = "") -> dict[str, Any]:
        with file_path.open("rb") as fh:
            return self._call(
                "sendDocument",
                data={"chat_id": str(chat_id), "caption": caption[:1024]},
                files={"document": (file_path.name, fh)},
            )

    def send_video(self, chat_id: str, video_path: Path, caption: str = "") -> dict[str, Any]:
        with video_path.open("rb") as fh:
            return self._call(
                "sendVideo",
                data={
                    "chat_id": str(chat_id),
                    "caption": caption[:1024],
                    "supports_streaming": "true",
                },
                files={"video": (video_path.name, fh)},
            )

    def send_alert(self, chat_id: str, job_id: str, error_code: str, details: str) -> None:
        """Post a clear, structured failure alert to Telegram (never swallows errors silently)."""
        msg = (
            f"[gemi-agent FAILURE]\n"
            f"job_id: {job_id}\n"
            f"error_code: {error_code}\n"
            f"details: {details[:3000]}"
        )
        try:
            self.send_message(chat_id, msg)
        except Exception as exc:  # noqa: BLE001 - still log loudly, caller exits non-zero
            logger.error("Failed to deliver Telegram alert for %s: %s", job_id, exc)


def download_from_gdrive_fallback(
    drive_file_id: str,
    dest: Path,
    service_account_json: str | None = None,
) -> Path:
    """Optional Google Drive fallback for raw clips exceeding the 20 MB Bot API limit."""
    sa_raw = (service_account_json or os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "")).strip()
    if not sa_raw:
        raise TelegramIOError(
            "Drive fallback requested (drive_file_id set), but GOOGLE_SERVICE_ACCOUNT_JSON is not configured.",
            error_code="ERR_GDRIVE_NOT_CONFIGURED",
        )
    try:
        from google.oauth2 import service_account
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaIoBaseDownload
    except ImportError as exc:
        raise TelegramIOError(
            "Google Drive fallback requires google-api-python-client and google-auth.",
            error_code="ERR_GDRIVE_DEPS_MISSING",
        ) from exc

    scopes = ["https://www.googleapis.com/auth/drive.readonly"]
    if Path(sa_raw).is_file():
        creds = service_account.Credentials.from_service_account_file(sa_raw, scopes=scopes)
    else:
        creds = service_account.Credentials.from_service_account_info(json.loads(sa_raw), scopes=scopes)

    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    request = service.files().get_media(fileId=drive_file_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    return dest
