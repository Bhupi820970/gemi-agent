import json
import os
import unittest
from pathlib import Path
from unittest import mock

from scripts.config import load_settings
from scripts.plan_queue import (
    _collect_schema_invalid_failures,
    _find_asset,
    _find_raw_source,
    _is_recorded_schema_invalid,
)
from scripts.render_fast import select_english_audio_index
from scripts.tg_io import ChannelItem

REPO_ROOT = Path(__file__).resolve().parent.parent
MKV = "Avengers_Endgame_2019_1080p_10bit_BluRay_x265_HEVC_Org_Hindi_DDP.mkv"


def item(mid, name=None, caption="", text="", mime=None, size=None, chat="raw"):
    return ChannelItem(
        message_id=mid,
        chat_id=chat,
        caption=caption,
        text=text,
        file_id=f"tg_msg:{chat}:{mid}" if name else None,
        file_name=name,
        file_size=size,
        mime_type=mime,
    )


class SearchQueryTests(unittest.TestCase):
    def test_search_query_matches_avengers_mkv(self):
        items = [
            item(1, "Some_Other_Movie_2018_1080p.mkv", mime="video/x-matroska"),
            item(2, MKV, mime="video/x-matroska", size=3918648757),
        ]
        found = _find_raw_source(items, search_query="Avengers Endgame 2019")
        self.assertIsNotNone(found)
        self.assertEqual(found.file_name, MKV)

    def test_search_query_prefers_video_over_subtitle(self):
        items = [
            item(2, MKV, mime="video/x-matroska"),
            item(3, "Avengers Endgame 2019 English.srt", mime="application/x-subrip"),
        ]
        found = _find_raw_source(items, search_query="Avengers Endgame 2019")
        self.assertEqual(found.file_name, MKV)

    def test_search_query_no_false_match(self):
        items = [item(1, "Avengers_Infinity_War_2018.mkv", mime="video/x-matroska")]
        self.assertIsNone(_find_raw_source(items, search_query="Avengers Endgame 2019"))

    def test_raw_filename_exact_then_substring(self):
        items = [item(1, MKV, mime="video/x-matroska"), item(2, "clip.mp4", mime="video/mp4")]
        self.assertEqual(_find_raw_source(items, raw_filename="clip.mp4").file_name, "clip.mp4")
        self.assertEqual(_find_raw_source(items, raw_filename="avengers_endgame_2019").file_name, MKV)

    def test_song_m21_hashtag(self):
        items = [
            item(5, "other.mp3", caption="#song_m210", mime="audio/mpeg", chat="data"),
            item(6, "m21.mp3", caption="#song_m21", mime="audio/mpeg", chat="data"),
        ]
        found = _find_asset(items, filename=None, hashtag="#song_m21")
        self.assertIsNotNone(found)
        self.assertEqual(found.file_name, "m21.mp3")
        self.assertIsNone(_find_asset([items[0]], hashtag="#song_m21"))


class SchemaInvalidSkipTests(unittest.TestCase):
    def _marker(self, mid, job, code):
        payload = {"job_id": job, "history_key": "k", "status": "failed", "error_code": code}
        return item(mid, text=f"#state_failed job:{job} key:k\n{json.dumps(payload)}", chat="data")

    def test_skip_recorded_schema_invalid_but_not_raw_missing(self):
        old_plan = json.loads((REPO_ROOT / "examples" / "sample_dialogue_plan.json").read_text())
        old_plan["job_id"] = "job_old_format"
        v2_plan = {"job_id": "job_v2"}
        data = [
            self._marker(10, "job_old_format", "ERR_SCHEMA_INVALID"),
            self._marker(11, "job_v2", "ERR_RAW_SOURCE_MISSING"),
            self._marker(12, "job_song", "ERR_SONG_MISSING"),
        ]
        jobs, msgs = _collect_schema_invalid_failures(data)
        self.assertEqual(jobs, {"job_old_format"})
        self.assertTrue(_is_recorded_schema_invalid(old_plan, jobs, msgs))
        self.assertFalse(_is_recorded_schema_invalid(v2_plan, jobs, msgs))
        self.assertFalse(_is_recorded_schema_invalid({"job_id": "job_song"}, jobs, msgs))

    def test_skip_by_msg_id(self):
        data = [item(20, text='#state_failed msg_id:7\n{"error_code": "ERR_SCHEMA_INVALID", "msg_id": 7}', chat="data")]
        jobs, msgs = _collect_schema_invalid_failures(data)
        self.assertTrue(_is_recorded_schema_invalid({}, jobs, msgs, source_msg_id=7))
        self.assertFalse(_is_recorded_schema_invalid({}, jobs, msgs, source_msg_id=8))


class EnglishAudioTests(unittest.TestCase):
    def test_hindi_then_english_picks_track_1(self):
        streams = [
            {"index": 1, "tags": {"language": "hin", "title": "Hindi"}},
            {"index": 2, "tags": {"language": "eng", "title": "English"}},
        ]
        self.assertEqual(select_english_audio_index(streams), 1)

    def test_title_english_without_language(self):
        streams = [
            {"index": 1, "tags": {"title": "Hindi DDP 5.1"}},
            {"index": 2, "tags": {"title": "English DDP 5.1"}},
        ]
        self.assertEqual(select_english_audio_index(streams), 1)

    def test_no_english_returns_none(self):
        streams = [{"index": 1, "tags": {"language": "hin"}}, {"index": 2, "tags": {"language": "tam"}}]
        self.assertIsNone(select_english_audio_index(streams))

    def test_commentary_deprioritised(self):
        streams = [
            {"index": 1, "tags": {"language": "eng", "title": "English Commentary"}},
            {"index": 2, "tags": {"language": "eng", "title": "English"}},
        ]
        self.assertEqual(select_english_audio_index(streams), 1)


class SettingsTests(unittest.TestCase):
    def test_load_settings_without_userbot_env(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("TG_")}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch("scripts.config.load_dotenv", lambda *a, **k: None):
            s = load_settings(require_telegram=False)
        self.assertIsNone(s.tg_session)
        self.assertIsNone(s.tg_api_id)
        self.assertIsNone(s.tg_api_hash)

    def test_load_settings_with_userbot_env(self):
        env = {"TG_SESSION": "abc", "TG_API_ID": "12345", "TG_API_HASH": "hash"}
        with mock.patch.dict(os.environ, env), mock.patch("scripts.config.load_dotenv", lambda *a, **k: None):
            s = load_settings(require_telegram=False)
        self.assertEqual((s.tg_session, s.tg_api_id, s.tg_api_hash), ("abc", 12345, "hash"))


if __name__ == "__main__":
    unittest.main()
