"""Sanity tests for gemi-agent schema validation and ASS caption generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.captions import generate_serif_keyword_glow_ass
from scripts.config import REPO_ROOT
from scripts.schema_validator import PlanValidationError, validate_plan
from scripts.transcribe import WordTimestamp


class TestGemiAgentValidation(unittest.TestCase):
    def test_sample_dialogue_plan_valid(self) -> None:
        plan = json.loads((REPO_ROOT / "examples" / "sample_dialogue_plan.json").read_text(encoding="utf-8"))
        warnings = validate_plan(plan)
        self.assertIsInstance(warnings, list)

    def test_sample_music_only_plan_valid(self) -> None:
        plan = json.loads((REPO_ROOT / "examples" / "sample_music_only_plan.json").read_text(encoding="utf-8"))
        warnings = validate_plan(plan)
        self.assertIsInstance(warnings, list)

    def test_anime_requires_season_and_episode(self) -> None:
        plan = json.loads((REPO_ROOT / "examples" / "sample_music_only_plan.json").read_text(encoding="utf-8"))
        del plan["sources"][0]["season"]
        with self.assertRaises(PlanValidationError):
            validate_plan(plan)

    def test_music_only_rejects_dialogue_clip(self) -> None:
        plan = json.loads((REPO_ROOT / "examples" / "sample_music_only_plan.json").read_text(encoding="utf-8"))
        plan["timeline"][0]["type"] = "dialogue_clip"
        with self.assertRaises(PlanValidationError):
            validate_plan(plan)

    def test_rejects_invalid_song_id(self) -> None:
        plan = json.loads((REPO_ROOT / "examples" / "sample_dialogue_plan.json").read_text(encoding="utf-8"))
        plan["audio"]["song_id"] = "m99"
        with self.assertRaises(PlanValidationError):
            validate_plan(plan)

    def test_ass_caption_generation(self) -> None:
        words = [
            WordTimestamp(word="NEVER", start=0.2, end=0.5, probability=0.99),
            WordTimestamp(word="forget", start=0.55, end=0.9, probability=0.97),
            WordTimestamp(word="silence.", start=0.95, end=1.4, probability=0.98),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.ass"
            generate_serif_keyword_glow_ass(
                words,
                out,
                highlight_words={"NEVER": "red", "SILENCE": "cyan"},
            )
            content = out.read_text(encoding="utf-8")
            self.assertIn("Style: SerifGlow,Georgia", content)
            self.assertIn("NEVER", content)
            self.assertIn("\\1c&H004444FF", content)
            self.assertIn("\\1c&H00FFF04D", content)


if __name__ == "__main__":
    unittest.main()
