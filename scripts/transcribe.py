"""Fast CPU transcription via faster-whisper (base.en, int8, beam_size=1, VAD on)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger("gemi-agent.transcribe")


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float


def transcribe_clip_audio(
    audio_path: Path,
    *,
    model_name: str = "base.en",
    compute_type: str = "int8",
    beam_size: int = 1,
    cache_json: Path | None = None,
) -> list[WordTimestamp]:
    """Transcribe the cropped final clip's own audio for drift-free word timestamps."""
    if cache_json and cache_json.is_file():
        logger.info("Using cached word timestamps: %s", cache_json)
        raw = json.loads(cache_json.read_text(encoding="utf-8"))
        return [WordTimestamp(**item) for item in raw]

    from faster_whisper import WhisperModel

    logger.info(
        "Running faster-whisper model=%s compute_type=%s beam_size=%d vad=True on %s",
        model_name,
        compute_type,
        beam_size,
        audio_path.name,
    )
    model = WhisperModel(model_name, device="cpu", compute_type=compute_type)
    segments, _info = model.transcribe(
        str(audio_path),
        beam_size=beam_size,
        vad_filter=True,
        word_timestamps=True,
    )

    words: list[WordTimestamp] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            token = (w.word or "").strip()
            if not token:
                continue
            words.append(
                WordTimestamp(
                    word=token,
                    start=max(0.0, float(w.start)),
                    end=max(float(w.start) + 0.05, float(w.end)),
                    probability=float(getattr(w, "probability", 1.0)),
                )
            )

    if cache_json:
        cache_json.parent.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(
            json.dumps([asdict(w) for w in words], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return words
