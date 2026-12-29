"""Generates serif_keyword_glow ASS captions aligned strictly to clip audio timestamps."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from scripts.transcribe import WordTimestamp

# ASS colors are &HAABBGGRR (BGR order!)
COLOR_MAP_ASS = {
    "red": "&H004444FF",   # vibrant cinema red
    "gold": "&H0038D0FF",  # warm gold
    "cyan": "&H00FFF04D",  # crisp steel cyan
}
DEFAULT_TEXT_COLOR = "&H00FFFFFF"
SHADOW_COLOR = "&H90000000"


def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis >= 100:
        centis = 0
        secs += 1
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"


def _clean_key(word: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", word.upper())


def _chunk_words(words: list[WordTimestamp], max_words: int = 3) -> list[list[WordTimestamp]]:
    chunks: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    for w in words:
        current.append(w)
        ends_phrase = w.word.endswith((".", "!", "?", ","))
        if len(current) >= max_words or ends_phrase:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def generate_serif_keyword_glow_ass(
    words: Iterable[WordTimestamp],
    output_path: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    highlight_words: dict[str, str] | None = None,
    caption_fx: str = "minimal_pro",
    max_words_per_line: int = 3,
    time_offset_sec: float = 0.0,
) -> Path:
    """Write an ASS subtitle file anchored directly to the cropped clip's timestamps."""
    highlights = {_clean_key(k): v.lower() for k, v in (highlight_words or {}).items()}
    word_list = [w for w in words if w.word.strip()]
    font_size = max(44, int(round(height * 0.036)))
    margin_v = int(round(height * 0.24))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: SerifGlow,Georgia,{font_size},{DEFAULT_TEXT_COLOR},{DEFAULT_TEXT_COLOR},&H00121212,{SHADOW_COLOR},1,0,0,0,100,100,1,0,1,3,2,2,70,70,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines: list[str] = []
    for chunk in _chunk_words(word_list, max_words=max_words_per_line):
        start_t = chunk[0].start + time_offset_sec
        end_t = max(chunk[-1].end + time_offset_sec, start_t + 0.35)
        styled_tokens: list[str] = []
        for w in chunk:
            key = _clean_key(w.word)
            color_name = highlights.get(key)
            if color_name and color_name in COLOR_MAP_ASS:
                c = COLOR_MAP_ASS[color_name]
                styled_tokens.append(f"{{\\1c{c}\\bord4\\blur2}}{w.word}{{\\r}}")
            else:
                styled_tokens.append(w.word)
        fx_tag = "{\\fad(70,70)}" if caption_fx == "minimal_pro" else ""
        text = fx_tag + " ".join(styled_tokens)
        lines.append(
            f"Dialogue: 0,{format_ass_time(start_t)},{format_ass_time(end_t)},SerifGlow,,0,0,0,,{text}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return output_path
