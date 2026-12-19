"""3-channel Telegram I/O for gemi-agent.

- TelegramBotClient: Bot API sends/alerts, and listing/downloading fallback.
- TelethonUserbotClient: this repo's own MTProto userbot login. Reads full
  channel history (including files posted by the bot itself, which Bot API
  getUpdates never returns) and downloads files of any size (Bot API getFile
  is capped at 20 MB).
- Optional Google Drive fallback.
"""

from __future__ import annotations

import asyncio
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


MAX_BOT_UPLOAD_BYTES = 49 * 1024 * 1024  # Bot API multipart upload limit is 50 MB
USERBOT_FILE_ID_PREFIX = "tg_msg:"


class TelethonUserbotClient:
    """Synchronous wrapper around a Telethon userbot (MTProto) client.

    Uses this repo's own StringSession so it never shares a login with other repos.
    Connects lazily on first use and disconnects cleanly via close() / context manager.
    """

    def __init__(self, session: str, api_id: int, api_hash: str) -> None:
        if not session or not api_id or not api_hash:
            raise TelegramIOError(
                "Userbot requires TG_SESSION, TG_API_ID and TG_API_HASH.",
                error_code="ERR_USERBOT_CONFIG",
            )
        try:
            from telethon import TelegramClient
            from telethon.sessions import StringSession
        except ImportError as exc:
            raise TelegramIOError(
                "telethon is not installed; add it to requirements.txt.",
                error_code="ERR_USERBOT_DEPS_MISSING",
            ) from exc

        self._loop = asyncio.new_event_loop()
        try:
            self._client = TelegramClient(
                StringSession(session.strip()),
                int(api_id),
                api_hash.strip(),
                loop=self._loop,
                receive_updates=False,
            )
        except Exception as exc:  # noqa: BLE001 - do not leak session contents
            self._loop.close()
            raise TelegramIOError(
                f"Could not create userbot client ({type(exc).__name__}). Check TG_SESSION format.",
                error_code="ERR_USERBOT_SESSION_INVALID",
            ) from exc
        self._connected = False
        self._dialogs_loaded = False
        self._entities: dict[str, Any] = {}

    # --- lifecycle -------------------------------------------------------
    def __enter__(self) -> "TelethonUserbotClient":
        self.connect()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _run(self, coro: Any) -> Any:
        return self._loop.run_until_complete(coro)

    def connect(self) -> None:
        if self._connected:
            return

        async def _connect() -> None:
            await self._client.connect()
            if not await self._client.is_user_authorized():
                raise TelegramIOError(
                    "Userbot session is not authorized (logged out or revoked). "
                    "A new TG_SESSION login is needed for gemi-agent.",
                    error_code="ERR_USERBOT_UNAUTHORIZED",
                )

        try:
            self._run(_connect())
        except TelegramIOError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TelegramIOError(
                f"Userbot connect failed: {type(exc).__name__}: {exc}",
                error_code="ERR_USERBOT_CONNECT",
            ) from exc
        self._connected = True

    def close(self) -> None:
        try:
            if self._connected and not self._loop.is_closed():
                self._run(self._client.disconnect())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Userbot disconnect error: %s", type(exc).__name__)
        finally:
            self._connected = False
            if not self._loop.is_closed():
                try:
                    pending = asyncio.all_tasks(self._loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                except Exception:  # noqa: BLE001
                    pass
                self._loop.close()

    # --- entity resolution ----------------------------------------------
    async def _resolve_entity(self, channel_id: str) -> Any:
        key = str(channel_id).strip()
        if key in self._entities:
            return self._entities[key]

        peer: Any
        try:
            peer = int(key)
        except ValueError:
            peer = key  # @username or t.me link

        entity = None
        try:
            entity = await self._client.get_entity(peer)
        except Exception:  # noqa: BLE001 - fresh StringSession has no cached peers
            entity = None

        if entity is None:
            # A fresh StringSession does not know channel access hashes until
            # dialogs are fetched once.
            from telethon import utils

            dialogs = await self._client.get_dialogs(limit=None)
            self._dialogs_loaded = True
            wanted_ids: set[int] = set()
            if isinstance(peer, int):
                wanted_ids.add(peer)
                if peer > 0:
                    wanted_ids.add(int(f"-100{peer}"))
            for dialog in dialogs:
                ent = dialog.entity
                marked = utils.get_peer_id(ent)
                bare = getattr(ent, "id", None)
                uname = (getattr(ent, "username", None) or "").lower()
                if marked in wanted_ids or bare in wanted_ids or (
                    isinstance(peer, str) and uname and uname == peer.lstrip("@").lower()
                ):
                    entity = ent
                    break

        if entity is None:
            try:
                entity = await self._client.get_entity(peer)
            except Exception as exc:  # noqa: BLE001
                raise TelegramIOError(
                    f"Userbot could not resolve channel {key!r}. Make sure the userbot account "
                    f"is a member/admin of that channel. ({type(exc).__name__})",
                    error_code="ERR_USERBOT_CHANNEL_UNRESOLVED",
                ) from exc

        self._entities[key] = entity
        return entity

    # --- listing ----------------------------------------------------------
    @staticmethod
    def _item_from_message(msg: Any, channel_id: str) -> ChannelItem:
        file_name = None
        file_size = None
        mime_type = None
        file_id = None
        f = getattr(msg, "file", None)
        if f is not None and getattr(msg, "media", None) is not None and (
            getattr(msg, "document", None) is not None
        ):
            file_name = getattr(f, "name", None)
            file_size = getattr(f, "size", None)
            mime_type = getattr(f, "mime_type", None)
            file_id = f"{USERBOT_FILE_ID_PREFIX}{channel_id}:{msg.id}"
            if not file_name:
                ext = getattr(f, "ext", None) or ""
                if getattr(msg, "video", None) is not None:
                    file_name = f"video_{msg.id}{ext or '.mp4'}"
                elif getattr(msg, "audio", None) is not None or getattr(msg, "voice", None) is not None:
                    file_name = f"audio_{msg.id}{ext or '.mp3'}"
                else:
                    file_name = f"file_{msg.id}{ext}"
        text = getattr(msg, "message", "") or ""
        return ChannelItem(
            message_id=int(msg.id),
            chat_id=str(channel_id),
            caption=text if file_id else "",
            text="" if file_id else text,
            file_id=file_id,
            file_name=file_name,
            file_size=file_size,
            mime_type=mime_type,
        )

    def list_channel_items(self, channel_id: str, limit: int = 200) -> list[ChannelItem]:
        """Read real channel history, returned oldest-to-newest (callers use reversed())."""
        self.connect()

        async def _list() -> list[ChannelItem]:
            entity = await self._resolve_entity(channel_id)
            items: list[ChannelItem] = []
            async for msg in self._client.iter_messages(entity, limit=limit):
                if getattr(msg, "action", None) is not None:
                    continue  # service messages
                items.append(self._item_from_message(msg, str(channel_id).strip()))
            items.reverse()  # iter_messages yields newest first
            return items

        try:
            return self._run(_list())
        except TelegramIOError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TelegramIOError(
                f"Userbot failed to list channel {channel_id}: {type(exc).__name__}: {exc}",
                error_code="ERR_USERBOT_LIST",
            ) from exc

    # --- download ---------------------------------------------------------
    def download_message_media(self, channel_id: str, message_id: int, dest: Path) -> Path:
        """Download a channel message's media of any size (no 20 MB Bot API limit)."""
        self.connect()
        dest = Path(dest)

        async def _download() -> Path:
            entity = await self._resolve_entity(channel_id)
            msg = await self._client.get_messages(entity, ids=int(message_id))
            if msg is None or getattr(msg, "media", None) is None:
                raise TelegramIOError(
                    f"Message {message_id} in channel {channel_id} has no downloadable media.",
                    error_code="ERR_USERBOT_NO_MEDIA",
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            expected = getattr(getattr(msg, "file", None), "size", None)
            last_pct = [-10]

            def _progress(done: int, total: int) -> None:
                if total:
                    pct = int(done * 100 / total)
                    if pct >= last_pct[0] + 10:
                        last_pct[0] = pct
                        logger.info(
                            "Userbot download %s: %d%% (%.1f / %.1f MB)",
                            dest.name, pct, done / 1e6, total / 1e6,
                        )

            result = await self._client.download_media(msg, file=str(dest), progress_callback=_progress)
            if not result or not dest.is_file():
                raise TelegramIOError(
                    f"Userbot download produced no file for message {message_id}.",
                    error_code="ERR_USERBOT_DOWNLOAD",
                )
            actual = dest.stat().st_size
            if expected and actual != int(expected):
                raise TelegramIOError(
                    f"Incomplete download of {dest.name}: got {actual} bytes, expected {expected}.",
                    error_code="ERR_USERBOT_DOWNLOAD_INCOMPLETE",
                )
            return dest

        try:
            return self._run(_download())
        except TelegramIOError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TelegramIOError(
                f"Userbot download failed for message {message_id}: {type(exc).__name__}: {exc}",
                error_code="ERR_USERBOT_DOWNLOAD",
            ) from exc

    # --- upload -----------------------------------------------------------
    def upload_video(self, channel_id: str, video_path: Path, caption: str = "") -> Any:
        """Upload a video via MTProto (supports files > 50 MB, unlike Bot API)."""
        self.connect()
        video_path = Path(video_path)

        async def _upload() -> Any:
            entity = await self._resolve_entity(channel_id)
            return await self._client.send_file(
                entity,
                str(video_path),
                caption=caption[:1024],
                supports_streaming=True,
            )

        try:
            return self._run(_upload())
        except TelegramIOError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TelegramIOError(
                f"Userbot upload failed for {video_path.name}: {type(exc).__name__}: {exc}",
                error_code="ERR_USERBOT_UPLOAD",
            ) from exc
