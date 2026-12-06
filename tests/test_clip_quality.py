"""Channel clip-quality rules: clean boundaries, the dull-stretch trim, the
quality floor and the copy limits (docs/architecture/shorts-automation.md,
"Clip quality")."""
import clip_rating
import clip_selection as cs
import content_screen
import shorts_pipeline as sp
import shorts_report as sr
import shorts_variants as sv


def W(text, s, e):
    return {"w": text, "s": s, "e": e}


TALK = [W("That", 0.0, 0.3), W("was", 0.35, 0.6), W("crazy.", 0.65, 1.0),
        W("But", 1.1, 1.3), W("with", 1.35, 1.5), W("how", 1.55, 1.7),
        W("important", 1.75, 2.2), W("it", 2.25, 2.4), W("is.", 2.45, 2.7),
        W("Watch", 4.0, 4.3), W("this", 4.35, 4.6)]


# --- clean boundaries -------------------------------------------------------

def test_a_continuation_opener_moves_back_to_the_sentence_start():
    assert cs.sentence_start(1.05, TALK) == 0.0


def test_a_start_inside_a_word_moves_to_a_sentence_start():
    assert cs.sentence_start(1.6, TALK) == 0.0


def test_a_start_in_a_pause_or_on_a_sentence_is_kept():
    assert cs.sentence_start(3.5, TALK) == 3.5      # next word is a sentence start
    assert cs.sentence_start(10.0, TALK) == 10.0    # no speech near


def test_the_whisper_word_shape_works_too():
    words = [{"word": w["w"], "start": w["s"], "end": w["e"]} for w in TALK]
    assert cs.sentence_start(1.05, words) == 0.0


def test_outro_starts_where_its_sentence_starts():
    words = TALK + [W("so", 20.0, 20.2), W("make", 20.25, 20.4), W("sure", 20.45, 20.6),
                    W("to", 20.65, 20.7), W("subscribe", 20.75, 21.2)]
    assert cs.outro_start(words) == 20.0
    assert cs.outro_start(words, after=21.0) is None
    assert cs.outro_start(TALK) is None


def test_outro_phrase_split_over_words():
    words = [W("Thanks", 5.0, 5.3), W("for", 5.35, 5.5), W("watching!", 5.55, 6.0)]
    assert cs.outro_start(words) == 5.0


def test_clean_bounds_moves_the_start_and_cuts_the_outro():
    words = TALK + [W("Subscribe", 20.0, 20.5), W("for", 20.55, 20.7), W("more.", 20.75, 21.0)]
    assert cs.clean_bounds(1.05, 25.0, words, 100, 5, 35) == (0.0, 19.9)


def test_clean_bounds_keeps_the_start_when_the_move_breaks_the_band():
    # Moving back to 0.0 would make the clip 35.05 s, over the 35 s band.
    assert cs.clean_bounds(1.05, 35.05, TALK, 100, 5, 35)[0] == 1.05


def test_fit_band_keeps_the_payoff_end():
    assert cs.fit_band(100.0, 115.0, 20, 35, 1000) == (95.0, 115.0)
    assert cs.fit_band(3.0, 15.0, 20, 35, 1000) == (0.0, 20.0)
    assert cs.fit_band(100.0, 150.0, 20, 35, 1000) == (115.0, 150.0)
    assert cs.fit_band(100.0, 125.0, 20, 35, 1000) == (100.0, 125.0)


def test_clean_boundaries_flag(monkeypatch):
    monkeypatch.delenv("CLEAN_BOUNDARIES", raising=False)
    assert not cs.clean_boundaries_enabled()
    monkeypatch.setenv("CLEAN_BOUNDARIES", "1")
    assert cs.clean_boundaries_enabled()


# --- edit: dull stretches and the outro --------------------------------------

def test_dull_wordless_stretch_is_cut_even_when_not_quiet():
    # 10 s at 0.1 s windows: engine noise throughout (never quiet), the
    # middle 3 s still and at half volume, action either side.
    env = [0.5] * 35 + [0.25] * 30 + [0.5] * 35
    motion = [10.0] * 35 + [0.5] * 30 + [10.0] * 35
    info = {}
    ranges = sv.keep_ranges([], 10.0, env, motion=motion, info=info)
    assert ranges == [(0.0, 3.6), (6.5, 10.0)]
    assert info["dull"] == 2.9 and info["quiet"] == 0.0


def test_dull_opening_and_tail_are_cut_whole():
    # The opening is cut up to DULL_PAD before the action, the tail from
    # DULL_PAD after it.
    env = [0.25] * 15 + [0.5] * 70 + [0.25] * 15
    motion = [0.5] * 15 + [10.0] * 70 + [0.5] * 15
    assert sv.keep_ranges([], 10.0, env, motion=motion) == [(1.5, 8.6)]


def test_ends_on_the_peak_when_the_tail_is_calm_but_bumpy():
    # A big moment at 5-6 s, then a calm tail with 1 s bumps that never make
    # one long dull run: the Short ends PEAK_TAIL after the moment.
    env = [0.5] * 60 + [0.3] * 40
    motion = [10.0] * 50 + [30.0] * 10 + ([2.0] * 10 + [14.0] * 10) * 2
    info = {}
    assert sv.keep_ranges([], 10.0, env, motion=motion, info=info) == [(0.0, 6.5)]
    assert info["ends_on_peak"] == 6.5


def test_a_spoken_reaction_after_the_peak_is_kept():
    env = [0.5] * 60 + [0.3] * 40
    motion = [10.0] * 50 + [30.0] * 10 + ([2.0] * 10 + [14.0] * 10) * 2
    words = [{"word": "wow", "start": 8.0, "end": 8.4}]
    info = {}
    assert sv.keep_ranges(words, 10.0, env, motion=motion, info=info) == [(0.0, 10.0)]
    assert "ends_on_peak" not in info


def test_dull_cuts_stop_at_the_budget():
    # 6 s of 10 dull: only 3.5 s (MAX_DULL_SHARE) may go.
    env = [0.5] * 20 + [0.25] * 60 + [0.5] * 20
    motion = [10.0] * 20 + [0.5] * 60 + [10.0] * 20
    info = {}
    ranges = sv.keep_ranges([], 10.0, env, motion=motion, info=info)
    assert ranges == [(0.0, 10.0)]
    assert info["dull"] == 0.0


def test_speech_is_never_dull():
    words = [{"word": "look", "start": 4.0, "end": 6.0}]
    env = [0.5] * 30 + [0.25] * 40 + [0.5] * 30
    motion = [10.0] * 30 + [0.5] * 40 + [10.0] * 30
    ranges = sv.keep_ranges(words, 10.0, env, motion=motion)
    kept = sum(b - a for a, b in ranges)
    assert any(a <= 4.0 and b >= 6.0 for a, b in ranges) and kept > 8.0


def test_no_motion_keeps_the_old_behaviour():
    env = [0.5] * 30 + [0.25] * 40 + [0.5] * 30
    assert sv.keep_ranges([], 10.0, env) == [(0.0, 10.0)]


def test_the_outro_is_cut_off_the_edit():
    words = [{"word": "Boom.", "start": 1.0, "end": 1.5},
             {"word": "Thanks", "start": 8.0, "end": 8.3},
             {"word": "for", "start": 8.35, "end": 8.5},
             {"word": "watching.", "start": 8.55, "end": 9.0}]
    info = {}
    ranges = sv.keep_ranges(words, 10.0, [0.5] * 100, info=info)
    assert ranges[-1][1] == 7.9 and info["outro_at"] == 8.0


def test_house_edit_spacing_and_caption_height():
    assert sv.PUNCH_GAP <= 4.0
    assert sv.CAPTION_MARGIN_V >= 0.25 * 288   # clear of the bottom 20% + the word


# --- quality floor -------------------------------------------------------------

def _cand(overall):
    return {"rating": {"overall": overall}} if overall is not None else {}


def test_floor_drops_candidates_under_it_or_unrated_but_keeps_the_best():
    shorts = [_cand(30), _cand(60), _cand(None), _cand(29), _cand(70)]
    keep, below = clip_rating.apply_floor(shorts, [4, 1, 0, 3, 2], 50)
    assert keep == [4, 1] and below == [0, 3, 2]
    assert shorts[0]["below_floor"] and shorts[2]["below_floor"]
    keep, below = clip_rating.apply_floor([_cand(20), _cand(10)], [0, 1], 50)
    assert keep == [0] and below == [1]


def test_render_floor_env(monkeypatch):
    monkeypatch.delenv("MIN_RENDER_SCORE", raising=False)
    assert clip_rating.render_floor() == 0.0
    monkeypatch.setenv("MIN_RENDER_SCORE", "50")
    assert clip_rating.render_floor() == 50.0
    monkeypatch.setenv("MIN_RENDER_SCORE", "junk")
    assert clip_rating.render_floor() == 0.0


def test_report_says_why_a_candidate_did_not_render():
    assert sr.skip_reason({"below_floor": True, "rating": {"overall": 30}}) \
        == "under quality floor"
    assert sr.skip_reason({"below_floor": True}) == "not rated"
    assert sr.skip_reason({"screen": {"flagged": True}}) == "screened out"
    assert sr.skip_reason({"screen": {"flagged": True, "gameplay_only": True}}) is None
    assert sr.skip_reason({}) is None


# --- copy limits ---------------------------------------------------------------

def test_hook_keeps_a_short_first_clause():
    assert content_screen.short_hook("Watch your jet, bro. Watch your jet!") == "Watch your jet"
    assert content_screen.short_hook("Alien in GTA! I have to capture this.") == "Alien in GTA!"
    assert content_screen.short_hook("Never text and drive") == "Never text and drive"
    # Nothing short to keep: unchanged rather than cut mid-phrase.
    long = "I did not mean for that to happen."
    assert content_screen.short_hook(long) == long


def test_title_fits_and_drops_part_numbers_and_tags():
    t = content_screen.short_title("Texting and Driving Is Hard in GTA 6 | Part 8/10 #gta6 #gaming")
    assert t == "Texting and Driving Is Hard in GTA 6"
    t = content_screen.short_title("The craziest thing that has ever happened to me in a video game")
    assert len(t) <= 45 and not t.endswith(" ")


def test_house_copy_holds_two_topical_tags_and_shorts():
    short = {"viral_hook_text": "Alien in GTA! I have to capture this.",
             "video_title_for_youtube_short": "Alien in GTA",
             "youtube_hashtags": ["#GTA", "#Gaming", "#FunnyMoments", "#Shorts"],
             "video_description_for_youtube_short": "Chaos. #GTA #Gaming #FunnyMoments #Shorts"}
    changed = content_screen.house_copy(short)
    assert short["youtube_hashtags"] == ["#GTA", "#Gaming", "#Shorts"]
    assert short["video_description_for_youtube_short"] == "Chaos. #GTA #Gaming #Shorts"
    assert short["viral_hook_text"] == "Alien in GTA!"
    assert "video_title_for_youtube_short" not in changed
    assert content_screen.house_copy(short) == []      # idempotent


def test_copy_prompt_states_the_channel_rules():
    prompt = content_screen.build_copy_prompt({}, "")
    assert "3-5 words" in prompt and "under 45 characters" in prompt


# --- runner ----------------------------------------------------------------------

def test_runner_sets_the_channel_rules_and_env_wins():
    env = sp.child_env(90, 3, None, None, base={})
    assert env["CLIP_MIN_SECONDS"] == "20" and env["CLIP_MAX_SECONDS"] == "35"
    assert env["CLEAN_BOUNDARIES"] == "1" and env["MIN_RENDER_SCORE"] == "50"
    assert env["MIN_SPEECH_WORDS_PER_MIN"] == "40" and env["VISION_KEEP_TRANSCRIPT"] == "1"
    env = sp.child_env(90, 3, None, None, base={"MIN_RENDER_SCORE": "0",
                                                "CLIP_MAX_SECONDS": "45"})
    assert env["MIN_RENDER_SCORE"] == "0" and env["CLIP_MAX_SECONDS"] == "45"
