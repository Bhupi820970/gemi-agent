"""Strict JSON Schema validation for gemi-agent edit plans."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from scripts.config import SCHEMA_PATH, SONGS_CATALOG_PATH

logger = logging.getLogger("gemi-agent.schema")


class PlanValidationError(ValueError):
    """Raised when a plan JSON violates plan_v2.schema.json or timeline invariants."""

    def __init__(self, message: str, error_code: str = "ERR_SCHEMA_INVALID") -> None:
        super().__init__(message)
        self.error_code = error_code


def load_schema(schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    with schema_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_songs_catalog(catalog_path: Path = SONGS_CATALOG_PATH) -> dict[str, dict[str, Any]]:
    with catalog_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_plan(plan: dict[str, Any], schema_path: Path = SCHEMA_PATH) -> list[str]:
    """Validate plan dict strictly. Returns non-fatal warnings; raises on error."""
    schema = load_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(plan), key=lambda e: list(e.path))
    if errors:
        formatted = []
        for err in errors:
            loc = ".".join(str(p) for p in err.path) or "<root>"
            formatted.append(f"[{loc}] {err.message}")
        raise PlanValidationError(
            "Plan failed schema validation:\n  - " + "\n  - ".join(formatted),
            error_code="ERR_SCHEMA_INVALID",
        )

    warnings: list[str] = []
    sources = plan["sources"]
    timeline = plan["timeline"]

    # Block ordering & time range sanity checks
    orders = [blk["block_order"] for blk in timeline]
    if len(orders) != len(set(orders)):
        raise PlanValidationError(
            "Duplicate block_order values found in timeline.",
            error_code="ERR_TIMELINE_ORDER",
        )

    total_montage = 0.0
    total_duration = 0.0
    for blk in timeline:
        if blk["end_sec"] <= blk["start_sec"]:
            raise PlanValidationError(
                f"Block {blk['block_order']} has end_sec <= start_sec "
                f"({blk['end_sec']} <= {blk['start_sec']}).",
                error_code="ERR_TIMELINE_RANGE",
            )
        src_idx = blk.get("source_index", 0)
        if src_idx < 0 or src_idx >= len(sources):
            raise PlanValidationError(
                f"Block {blk['block_order']} references out-of-range source_index={src_idx} "
                f"(sources length={len(sources)}).",
                error_code="ERR_SOURCE_INDEX",
            )
        dur = (blk["end_sec"] - blk["start_sec"]) / float(blk.get("speed", 1.0))
        total_duration += dur
        if blk["type"] == "beat_montage":
            total_montage += dur

    if plan["mode"] == "dialogue_montage" and total_montage > 15.5:
        warnings.append(
            f"beat_montage duration is {total_montage:.1f}s (recommended max 15s for dialogue_montage)."
        )

    if total_duration < 10.0 or total_duration > 90.0:
        warnings.append(f"Computed edit duration is {total_duration:.1f}s (typical target 40-50s).")

    # Check song_id against known catalog metadata
    catalog = load_songs_catalog()
    song_id = plan["audio"]["song_id"]
    if song_id not in catalog:
        warnings.append(
            f"song_id '{song_id}' is valid (m01-m43) but not yet listed in config/songs.json."
        )

    # Check beat_drop_sync_block_order references a real block
    sync_order = plan["audio"].get("beat_drop_sync_block_order")
    if sync_order is not None and sync_order not in orders:
        raise PlanValidationError(
            f"audio.beat_drop_sync_block_order={sync_order} does not match any timeline block_order {orders}.",
            error_code="ERR_SYNC_BLOCK_MISSING",
        )

    return warnings


def validate_plan_file(path: Path) -> tuple[dict[str, Any], list[str]]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise PlanValidationError(
            f"Malformed JSON in {path.name}: {exc}",
            error_code="ERR_JSON_PARSE",
        ) from exc

    warnings = validate_plan(data)
    return data, warnings
