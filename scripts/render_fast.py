"""Two-stage fast CPU FFmpeg render engine for gemi-agent.

Key fixes vs legacy tg-edit-factory:
- Target ~10-25 min on GitHub Actions CPU (down from 65-158 min).
- NO single-threaded `minterpolate` optical flow by default (clean cut or optional blend).
- Stage 1 intermediate cuts: `-preset ultrafast -crf 14` with `bilinear` scaling.
- Stage 2 final composite: `-preset veryfast -crf 18` with `unsharp` applied ONCE.
- Subtitle sync: `faster-whisper` transcribes the *cropped final dialogue audio* directly.
- Audio levels: strictly honors `audio.dialogue_vol_db` and `audio.montage_vol_db`
  (zero silent BED_BOOST_DB / -12 dB overrides!).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from scripts.captions import generate_serif_keyword_glow_ass
from scripts.transcribe import transcribe_clip_audio

logger = logging.getLogger("gemi-agent.render_fast")

LUT_FILTERS = {
    "cool_steel_cinema": "eq=contrast=1.08:saturation=0.88:brightness=-0.02,colorbalance=rs=-0.04:gs=0.01:bs=0.06:rh=-0.03:bh=0.05",
    "teal_orange": "eq=contrast=1.10:saturation=1.05,colorbalance=rs=-0.05:bs=0.06:rh=0.05:bh=-0.04",
    "warm_noir": "eq=contrast=1.14:saturation=0.65:brightness=-0.03,colorbalance=rs=0.04:gs=0.01:bs=-0.04",
    "neutral": "eq=contrast=1.02:saturation=1.0",
}


class RenderError(RuntimeError):
    """Raised when FFmpeg or rendering fails with explicit error code."""

    def __init__(self, message: str, error_code: str = "ERR_RENDER_FAILED") -> None:
        super().__init__(message)
        self.error_code = error_code


def _run_cmd(cmd: list[str], stage: str) -> None:
    logger.info("[%s] %s", stage, " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RenderError(
            f"Stage '{stage}' failed (exit {proc.returncode}):\n{proc.stderr[-2500:]}",
            error_code=f"ERR_FFMPEG_{stage.upper()}",
        )


def _probe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RenderError(f"ffprobe failed on {path.name}: {proc.stderr}", error_code="ERR_FFPROBE")
    return float(proc.stdout.strip())


_ENGLISH_LANG_TAGS = {"eng", "en", "english", "en-us", "en-gb", "eng-us"}
_ENGLISH_TITLE_RE = re.compile(r"\b(eng|english)\b", re.IGNORECASE)


def select_english_audio_index(streams: list[dict[str, Any]]) -> int | None:
    """Pick the audio-relative index of the English track from ffprobe audio streams.

    `streams` is the ordered list of audio streams (as returned by
    ffprobe -select_streams a). Returns None if no stream is tagged/titled English.
    Streams marked as commentary are deprioritised.
    """
    candidates: list[tuple[int, int]] = []
    for idx, st in enumerate(streams):
        tags = {str(k).lower(): str(v) for k, v in (st.get("tags") or {}).items()}
        lang = tags.get("language", "").strip().lower()
        title = tags.get("title", "") or tags.get("handler_name", "")
        is_english = lang in _ENGLISH_LANG_TAGS or bool(_ENGLISH_TITLE_RE.search(title))
        if not is_english:
            continue
        commentary = "comment" in title.lower() or bool(
            (st.get("disposition") or {}).get("comment")
        )
        candidates.append((1 if commentary else 0, idx))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def _probe_audio_streams(path: Path) -> list[dict[str, Any]]:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index,codec_name,channels:stream_tags:stream_disposition=default,comment",
        "-of", "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RenderError(f"ffprobe audio scan failed on {path.name}: {proc.stderr}", error_code="ERR_FFPROBE")
    try:
        return list(json.loads(proc.stdout or "{}").get("streams", []))
    except json.JSONDecodeError as exc:
        raise RenderError(f"ffprobe returned invalid JSON for {path.name}", error_code="ERR_FFPROBE") from exc


def english_audio_map(path: Path, cache: dict[str, str] | None = None) -> str:
    """Return '-map' specifier like '0:a:1' for the English audio stream, else '0:a:0'."""
    key = str(path)
    if cache is not None and key in cache:
        return cache[key]
    streams = _probe_audio_streams(path)
    idx = select_english_audio_index(streams)
    if idx is None:
        logger.warning(
            "No English-tagged audio stream found in %s (%d audio streams); using first audio stream 0:a:0.",
            path.name, len(streams),
        )
        spec = "0:a:0"
    else:
        tags = streams[idx].get("tags") or {}
        logger.info(
            "Using English audio stream 0:a:%d of %s (language=%r, title=%r).",
            idx, path.name, tags.get("language"), tags.get("title"),
        )
        spec = f"0:a:{idx}"
    if cache is not None:
        cache[key] = spec
    return spec


def _build_layout_filter(width: int, height: int, frame_mode: str, background: str) -> str:
    if frame_mode == "fill":
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={width}:{height}"
        )
    if frame_mode == "square":
        return (
            f"scale={width}:{width}:force_original_aspect_ratio=decrease:flags=bilinear,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        )
    # Default: landscape inside vertical black/blur canvas (fast bilinear)
    if background == "blur":
        return (
            f"split[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={width}:{height},boxblur=16:2[bg_blur];"
            f"[fg]scale={width}:-2:flags=bilinear[fg_s];"
            f"[bg_blur][fg_s]overlay=(W-w)/2:(H-h)/2"
        )
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bilinear,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
    )


def _escape_ass_path(path: Path) -> str:
    # Escape characters that FFmpeg's subtitles/ass filter treats specially
    raw = str(path.resolve()).replace("\\", "/")
    return raw.replace(":", "\\:").replace("'", "\\'")


def render_plan(
    plan: dict[str, Any],
    source_paths: list[Path],
    song_path: Path,
    work_dir: Path,
    output_mp4: Path,
    *,
    default_width: int = 1080,
    default_height: int = 1920,
    default_fps: int = 30,
    default_slowmo_mode: str = "cut",
    whisper_model: str = "base.en",
    whisper_compute_type: str = "int8",
    whisper_beam_size: int = 1,
) -> dict[str, Any]:
    """Execute two-stage fast render and return QA metrics dict."""
    t0 = time.monotonic()
    job_dir = work_dir / plan["job_id"]
    cuts_dir = job_dir / "cuts"
    cuts_dir.mkdir(parents=True, exist_ok=True)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    render_cfg = plan.get("render", {})
    width = int(render_cfg.get("width", default_width))
    height = int(render_cfg.get("height", default_height))
    fps = int(render_cfg.get("fps", default_fps))
    slowmo_mode = render_cfg.get("slowmo_mode", default_slowmo_mode)
    if slowmo_mode not in {"cut", "blend"}:
        raise RenderError(f"Invalid slowmo_mode={slowmo_mode!r}", error_code="ERR_BAD_SLOWMO_MODE")

    layout = plan["layout"]
    color_cfg = plan["color_grade"]
    caption_cfg = plan["caption_engine"]
    audio_cfg = plan["audio"]

    # Honor exact configured dB gains — NO hidden BED_BOOST_DB / -12 dB override!
    dialogue_vol_db = float(audio_cfg["dialogue_vol_db"])
    montage_vol_db = float(audio_cfg["montage_vol_db"])
    beat_drop_sec = float(audio_cfg["beat_drop_sec"])
    sync_order = audio_cfg.get("beat_drop_sync_block_order")

    timeline = sorted(plan["timeline"], key=lambda b: b["block_order"])

    # --- STAGE 1: Fast intermediate cuts (-preset ultrafast -crf 14, bilinear) ---
    cut_files: list[Path] = []
    block_durations: list[dict[str, Any]] = []
    cumulative = 0.0
    beat_drop_video_time = 0.0

    layout_vf = _build_layout_filter(width, height, layout["frame_mode"], layout["background"])
    language_free = bool(plan.get("language_free", False))
    audio_map_cache: dict[str, str] = {}

    for idx, blk in enumerate(timeline):
        src_path = source_paths[blk.get("source_index", 0)]
        start_s = float(blk["start_sec"])
        end_s = float(blk["end_sec"])
        speed = float(blk.get("speed", 1.0))
        seg_dur = end_s - start_s
        out_path = cuts_dir / f"cut_{idx:02d}_{blk['type']}.mp4"

        if blk["block_order"] == sync_order:
            beat_drop_video_time = cumulative

        pts_factor = 1.0 / speed
        vf_parts = [layout_vf]
        if abs(speed - 1.0) > 1e-3:
            vf_parts.append(f"setpts={pts_factor:.6f}*PTS")
        if slowmo_mode == "blend" and speed < 0.99:
            # Lightweight frame-blending instead of single-threaded minterpolate optical flow
            vf_parts.append(f"minterpolate=fps={fps}:mi_mode=blend")
        else:
            vf_parts.append(f"fps={fps}")
        vf_parts.append("format=yuv420p")
        vf = ",".join(vf_parts)

        if blk["type"] == "dialogue_clip":
            af = f"atempo={speed:.4f}" if 0.5 <= speed <= 2.0 else "anull"
            # Dialogue edits must use the English audio track of multi-audio files.
            audio_spec = english_audio_map(src_path, audio_map_cache) if not language_free else "0:a:0"
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{start_s:.3f}",
                "-t", f"{seg_dur:.3f}",
                "-i", str(src_path),
                "-map", "0:v:0", "-map", audio_spec,
                "-vf", vf,
                "-af", f"{af},aresample=48000",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14",
                "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                str(out_path),
            ]
        else:
            # Mute raw audio during beat_montage; generate clean silent track for uniform concat
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{start_s:.3f}",
                "-t", f"{seg_dur:.3f}",
                "-i", str(src_path),
                "-f", "lavfi", "-t", f"{seg_dur / speed:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                "-map", "0:v:0", "-map", "1:a:0",
                "-vf", vf,
                "-shortest",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14",
                "-c:a", "aac", "-b:a", "128k", "-ac", "2",
                str(out_path),
            ]

        _run_cmd(cmd, stage=f"cut_{idx:02d}")
        actual_dur = _probe_duration(out_path)
        block_durations.append(
            {
                "block_order": blk["block_order"],
                "type": blk["type"],
                "start": round(cumulative, 3),
                "end": round(cumulative + actual_dur, 3),
                "duration": round(actual_dur, 3),
            }
        )
        cumulative += actual_dur
        cut_files.append(out_path)

    # Concatenate Stage 1 cuts
    concat_list = job_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in cut_files) + "\n",
        encoding="utf-8",
    )
    stitched_mp4 = job_dir / "stitched.mp4"
    _run_cmd(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy",
            str(stitched_mp4),
        ],
        stage="concat",
    )
    total_video_dur = _probe_duration(stitched_mp4)

    # --- SUBTITLE SYNC: transcribe the *cropped final clip's own audio* (zero drift!) ---
    ass_path: Path | None = None
    word_count = 0
    if plan["mode"] == "dialogue_montage" and not plan.get("language_free", False) and caption_cfg["style"] == "serif_keyword_glow":
        dialogue_audio_wav = job_dir / "cropped_final_audio.wav"
        _run_cmd(
            [
                "ffmpeg", "-y",
                "-i", str(stitched_mp4),
                "-vn", "-ac", "1", "-ar", "16000",
                str(dialogue_audio_wav),
            ],
            stage="extract_clip_audio",
        )
        words = transcribe_clip_audio(
            dialogue_audio_wav,
            model_name=whisper_model,
            compute_type=whisper_compute_type,
            beam_size=whisper_beam_size,
            cache_json=job_dir / "whisper_words.json",
        )
        word_count = len(words)
        ass_path = job_dir / "captions.ass"
        generate_serif_keyword_glow_ass(
            words,
            ass_path,
            width=width,
            height=height,
            highlight_words=caption_cfg.get("highlight_words", {}),
            caption_fx=caption_cfg.get("caption_fx", "minimal_pro"),
            time_offset_sec=0.0,
        )

    # --- AUDIO BED GAIN: strict honor of dialogue_vol_db & montage_vol_db ---
    music_start_offset = max(0.0, beat_drop_sec - beat_drop_video_time)
    volume_expr_parts = []
    for seg in block_durations:
        db = dialogue_vol_db if seg["type"] == "dialogue_clip" else montage_vol_db
        gain = 10 ** (db / 20.0)
        volume_expr_parts.append(
            f"if(between(t,{seg['start']:.3f},{seg['end']:.3f}),{gain:.6f},"
        )
    volume_expr = "".join(volume_expr_parts) + "1.0" + (")" * len(volume_expr_parts))

    # --- STAGE 2: Final composite (-preset veryfast -crf 18, unsharp ONCE) ---
    lut_filter = LUT_FILTERS.get(color_cfg["lut_preset"], LUT_FILTERS["cool_steel_cinema"])
    sharpen = float(color_cfg["sharpen_strength"])
    vf_final_parts = [lut_filter]
    if sharpen > 0:
        vf_final_parts.append(f"unsharp=5:5:{sharpen:.2f}:5:5:0.0")
    if ass_path is not None:
        vf_final_parts.append(f"ass='{_escape_ass_path(ass_path)}'")
    vf_final = ",".join(vf_final_parts)

    audio_filter = (
        f"[1:a]atrim=start={music_start_offset:.3f}:duration={total_video_dur:.3f},"
        f"asetpts=PTS-STARTPTS,volume='{volume_expr}':eval=frame,aresample=48000[music];"
        f"[0:a]aresample=48000[dlg];"
        f"[dlg][music]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
    )

    _run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(stitched_mp4),
            "-i", str(song_path),
            "-filter_complex", f"[0:v]{vf_final}[vout];{audio_filter}",
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(output_mp4),
        ],
        stage="final_composite",
    )

    elapsed_sec = round(time.monotonic() - t0, 2)
    qa_report = {
        "job_id": plan["job_id"],
        "history_key": plan["history_key"],
        "title": plan["title"],
        "content_type": plan["content_type"],
        "mode": plan["mode"],
        "language_free": plan["language_free"],
        "song_id": audio_cfg["song_id"],
        "dialogue_vol_db_applied": dialogue_vol_db,
        "montage_vol_db_applied": montage_vol_db,
        "beat_drop_sec": beat_drop_sec,
        "music_start_offset_sec": round(music_start_offset, 3),
        "canvas": f"{width}x{height}@{fps}fps",
        "slowmo_mode": slowmo_mode,
        "final_duration_sec": round(total_video_dur, 3),
        "output_size_mb": round(output_mp4.stat().st_size / (1024 * 1024), 2),
        "caption_style": caption_cfg["style"],
        "caption_words_aligned": word_count,
        "render_elapsed_sec": elapsed_sec,
        "blocks": block_durations,
        "status": "ok",
    }
    return qa_report
