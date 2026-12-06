import numpy as np

import clip_rating
import shorts_pipeline as sp
import shorts_report as sr
import streamer_signals as ss


def _face(mouth_open=0, shift=0, px=64):
    """A synthetic face crop: textured eyes band, a mouth bar that opens."""
    rng = np.random.default_rng(0)
    f = rng.integers(60, 200, size=(px, px)).astype(np.uint8)
    r0, r1, c0, c1 = ss.mouth_rect(px)
    mid = (r0 + r1) // 2
    f[mid - 1 - mouth_open:mid + 1 + mouth_open, c0 + 4:c1 - 4] = 10
    return np.roll(f, shift, axis=1)


def test_talking_mouth_scores_and_a_still_face_does_not():
    still = ss.frame_diffs(np.stack([_face(0), _face(0), _face(0)]))
    talk = ss.frame_diffs(np.stack([_face(0), _face(4), _face(0)]))
    assert max(still) == 0.0
    assert min(talk) > 1.0


def test_a_head_that_moves_is_not_speech():
    moved = ss.frame_diffs(np.stack([_face(0, 0), _face(0, 3), _face(0, 6)]))
    talk = ss.frame_diffs(np.stack([_face(0), _face(4)]))
    assert max(moved) < 0.2 * talk[0]


def test_phase_shift_finds_small_moves_and_ignores_big_ones():
    a = _face(0)
    assert ss.phase_shift(a, np.roll(a, 3, axis=1)) == (0, -3)
    assert ss.phase_shift(a, np.roll(a, 20, axis=1)) == (0, 0)


def test_per_second_groups_by_source_second():
    got = ss.per_second([1, 2, 3, 4, 5, 6], 100.0, fps=5)
    assert got == {100: 2.5, 101: 5.5}


def test_calibrate_needs_data_and_a_minimum_spread():
    assert ss.calibrate([1.0] * 10) is None
    lo, hi = ss.calibrate([1.0] * 30)
    assert abs((hi - lo) - ss.MIN_SPREAD) < 1e-9


def test_window_signal_attributes_words_to_the_streamer():
    seconds = {s: (5.0 if 10 <= s < 15 else 0.0) for s in range(0, 20)}
    words = ([{"s": t + 0.1, "e": t + 0.4} for t in range(10, 15)]      # said while active
             + [{"start": t + 0.1, "end": t + 0.4} for t in range(0, 5)])  # the game's
    sig = ss.window_signal(seconds, 0, 19, words, calib=(0.0, 4.0))
    assert sig["active_share"] == 0.25
    assert sig["word_share"] == 0.5
    assert sig["reaction"] == 0.375
    assert ss.window_signal(seconds, 0, 19, words, calib=None) is None
    assert ss.window_signal({}, 0, 19, words, calib=(0, 1)) is None


def test_window_without_words_uses_active_share():
    seconds = {s: 5.0 for s in range(10)}
    assert ss.window_signal(seconds, 0, 9, [], (0.0, 4.0))["reaction"] == 1.0


def test_adjusted_score_and_rerank():
    assert ss.adjusted_score(80, 0.0) == 40.0
    assert ss.adjusted_score(60, 1.0) == 90.0
    scored = [{"id": "a", "score": 90}, {"id": "b", "score": 70},
              {"id": "c", "score": 60}, {"id": "d", "score": 50}]
    sig = {"a": {"reaction": 0.05}, "b": {"reaction": 0.6}, "c": {"reaction": 0.4}}
    out = ss.rerank_windows(scored, {}, sig, pool=3)
    assert [w["id"] for w in out] == ["b", "c", "a", "d"]
    assert out[0]["text_score"] == 70 and out[0]["reaction"] == 0.6
    assert out[-1] == {"id": "d", "score": 50}      # outside the pool: untouched


def test_merge_and_split_spans():
    assert ss.merge_spans([(10, 20), (21, 30), (50, 60), (2, 5)]) == [(2, 5), (10, 30), (50, 60)]
    assert ss.split_at_blocks([(590, 1210)], block=600) == [
        (0, 590.0, 600), (1, 600, 1200), (2, 1200, 1210.0)]


def test_seated_person_prefers_the_big_still_one_over_an_icon():
    icon = (1850, 380, 30, 140)        # tracker portrait: still, tall enough, small
    cam = (1200, 700, 450, 380)         # the streamer
    hero = lambda i: (300 + 80 * i, 400, 200, 500)   # moves every frame
    frames = [[icon, cam, hero(i)] for i in range(8)]
    assert ss.seated_person(frames, 1080, need=4) == cam
    assert ss.seated_person([[(1850, 380, 30, 60)]] * 8, 1080, need=4) is None


def test_meter_follows_blocks_and_skips_blocks_without_a_webcam():
    calls = []

    def find(path, s, e, corners=None):
        return None if s >= 600 else ("br", (10, 10, 50, 50))

    def decode(path, s, e, face):
        calls.append((s, e))
        return {t: float(t % 3) for t in range(int(s), int(e))}

    m = ss.Meter("x.mp4", find=find, decode=decode)
    m.measure([(500, 700)])
    assert calls == [(500.0, 600)]
    assert m.faces == {0: (10, 10, 50, 50), 1: None}
    m.measure([(500, 600)])
    assert len(calls) == 1               # cached


def test_score_windows_and_candidates_with_a_fake_meter():
    def decode(path, s, e, face):
        return {t: (6.0 if t >= 200 else 0.5) for t in range(int(s), int(e))}

    m = ss.Meter("x.mp4", find=lambda *a, **k: ("br", (0, 0, 10, 10)), decode=decode)
    wins = [{"id": "q", "start": 100, "end": 190}, {"id": "loud", "start": 200, "end": 290}]
    sig = ss.score_windows(m, wins, [])
    assert sig["loud"]["reaction"] > 0.9 and sig["q"]["reaction"] == 0.0
    shorts = [{"start": 110, "end": 140, "rating": {"overall": 70}},
              {"start": 210, "end": 240, "rating": {"overall": 70}}]
    assert ss.score_candidates(m, shorts, []) == 2
    assert ss.gate(shorts[0]) is True and shorts[0]["rating"]["overall"] == ss.GATE_CAP
    assert shorts[0]["rating"]["overall_before_gates"] == 70
    assert ss.gate(shorts[1]) is False and shorts[1]["rating"]["overall"] == 70


def test_gate_needs_signal_and_rating(monkeypatch):
    assert ss.gate({"rating": {"overall": 70}}) is False
    assert ss.gate({"streamer": {"reaction": 0.0}, "rating": None}) is False
    monkeypatch.setenv("STREAMER_REACTION_MIN", "0.5")
    s = {"streamer": {"reaction": 0.3}, "rating": {"overall": 30}}
    assert ss.gate(s) is True and s["rating"]["overall"] == 30   # already under the cap
    assert s["rating"]["gates"] == ["streamer_silent"]


def test_enabled_and_pool_env(monkeypatch):
    monkeypatch.delenv("STREAMER_REACTION", raising=False)
    assert not ss.enabled()
    monkeypatch.setenv("STREAMER_REACTION", "1")
    assert ss.enabled()
    monkeypatch.setenv("STREAMER_POOL_FACTOR", "0.2")
    assert ss.pool_factor() == 1.0


# --- cutscene gate (clip_rating) ------------------------------------------- #

def _data(kinds):
    item = {"score": 8, "rationale": "x"}
    return {c: item for c in clip_rating.CRITERIA} | {"summary": "s", "frame_kinds": kinds}


def test_cutscene_share_counts_game_frames_only():
    assert clip_rating.cutscene_share(["cutscene", "gameplay", "other", "other"]) == 0.5
    assert clip_rating.cutscene_share(["other"]) == 0.0
    assert clip_rating.frame_kinds(["Gameplay", "boss fight", 3], 2) == ["gameplay", "other"]


def test_mostly_cutscene_clip_is_capped():
    r = clip_rating._parse_rating(_data(["cutscene"] * 4 + ["gameplay"] * 2), "m", 6, True)
    assert r["gates"] == ["cutscene"] and r["overall"] == clip_rating.GATE_CAP
    assert r["overall_before_gates"] == 80.0
    assert r["footage"]["cutscene_share"] == 0.667


def test_gameplay_clip_and_gate_off_are_not_capped():
    r = clip_rating._parse_rating(_data(["gameplay"] * 5 + ["cutscene"]), "m", 6, True)
    assert "gates" not in r and r["overall"] == 80.0
    r = clip_rating._parse_rating(_data(["cutscene"] * 6), "m", 6, False)
    assert "footage" not in r and r["overall"] == 80.0


def test_gate_prompt_and_frames(monkeypatch):
    short = {"start": 0, "end": 30}
    assert "frame_kinds" in clip_rating.build_prompt(short, "", 6, gate=True)
    assert "frame_kinds" not in clip_rating.build_prompt(short, "", 6, gate=False)
    monkeypatch.delenv("CUTSCENE_GATE", raising=False)
    assert clip_rating.frames_wanted() == 3
    monkeypatch.setenv("CUTSCENE_GATE", "1")
    assert clip_rating.frames_wanted() == clip_rating.GATE_FRAMES


def test_report_names_the_gate():
    item = {"below_floor": True, "rating": {"overall": 40, "gates": ["cutscene", "streamer_silent"]}}
    assert sr.skip_reason(item) == "cutscene, streamer silent"


def test_runner_turns_both_signals_on_and_env_wins():
    env = sp.child_env(90, 3, None, None, base={})
    assert env["STREAMER_REACTION"] == "1" and env["CUTSCENE_GATE"] == "1"
    env = sp.child_env(90, 3, None, None, base={"STREAMER_REACTION": "0"})
    assert env["STREAMER_REACTION"] == "0"


def test_runner_passes_a_precomputed_transcript():
    cmd = sp.main_command(None, "/o", "/v.mp4", "/t.json")
    assert cmd[-2:] == ["--transcript", "/t.json"]
    assert "--transcript" not in sp.main_command("https://x", "/o")


def test_floor_never_keeps_a_gated_best():
    shorts = [{"rating": {"overall": 40, "gates": ["cutscene"]}}, {"rating": {"overall": 30}}]
    keep, below = clip_rating.apply_floor(shorts, [0, 1], 50)
    assert keep == [] and below == [0, 1]


# --- stream vision ---------------------------------------------------------- #

import clip_selection as cs
import gemini_worker


def test_stretches_around_widens_clamps_and_merges():
    wins = [{"start": 100, "end": 190}, {"start": 200, "end": 290}, {"start": 1000, "end": 1090},
            {"start": 10, "end": 50}]
    assert cs.stretches_around(wins, 30, 1100) == [(0.0, 320.0), (970.0, 1100.0)]


def test_speaker_lines_keeps_only_the_streamers_words():
    seconds = {s: (5.0 if 12 <= s < 14 else 0.0) for s in range(10, 20)}
    words = [{"w": "game", "s": 10.1, "e": 10.4}, {"w": "oh", "s": 12.1, "e": 12.3},
             {"w": "no", "s": 13.1, "e": 13.4}, {"w": "more", "s": 15.1, "e": 15.4},
             {"word": "later", "start": 18.1, "end": 18.3}]
    assert ss.speaker_lines(seconds, (0.0, 4.0), words, 10, 20) == [[2.1, "oh no"]]
    assert ss.speaker_lines(seconds, None, words, 10, 20) == []
    hint = ss.lines_hint([[2.1, "oh no"]])
    assert "STREAMER_LINES" in hint and '"oh no"' in hint
    assert ss.lines_hint([]) == ""


def test_stream_prompt_formats_like_the_vision_prompt():
    text = gemini_worker.STREAM_VISUAL_PROMPT_TEMPLATE.format(
        video_duration=150, language="en", min_clips=1, max_clips=2, min_secs=20, max_secs=35)
    assert "cutscene" in text.lower() and "150" in text


def test_runner_sets_stream_vision_and_the_stream_flag():
    env = sp.child_env(90, 3, None, None, base={})
    assert env["STREAM_VISION"] == "1"
    assert "SOURCE_IS_STREAM" not in env


def test_rating_client_has_a_call_timeout(monkeypatch):
    seen = {}
    import google.genai as genai

    class Fake:
        def __init__(self, api_key, http_options=None):
            seen["timeout"] = http_options.timeout
    monkeypatch.setattr(genai, "Client", Fake)
    clip_rating.make_client("k")
    assert seen["timeout"] == clip_rating.CALL_TIMEOUT_MS
