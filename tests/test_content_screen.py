"""content_screen: smoking screen over ranked candidates (no Gemini, no video)."""
import content_screen as cs


def _shorts(n):
    return [{"candidate_index": i + 1, "start": 10.0 * i, "end": 10.0 * i + 30} for i in range(n)]


def test_frame_times_one_every_two_seconds_capped():
    assert len(cs.frame_times(0, 30)) == 16
    assert len(cs.frame_times(0, 600)) == cs.MAX_FRAMES
    assert len(cs.frame_times(5, 5.5)) == 1
    assert cs.frame_times(5, 5) == []
    t = cs.frame_times(100, 130)
    assert 100 < t[0] < t[-1] < 130


def test_flagged_candidates_are_skipped_and_the_next_clean_one_fills_in():
    shorts = _shorts(6)
    order = [3, 0, 5, 1, 2, 4]
    smokers = {0, 1}
    seen = []

    def screen(short):
        k = short["candidate_index"] - 1
        seen.append(k)
        flagged = k in smokers
        return {"flagged": flagged, "at": [4.0] if flagged else [], "what": "x"}, []
    kept, _ = cs.pick_clean(shorts, order, "v.mp4", 3, screen=screen)
    assert kept == [3, 5, 2]
    assert seen == [3, 0, 5, 1, 2]            # stops once three are clean
    assert shorts[0]["screen"]["flagged"] is True
    assert "screen" not in shorts[4]          # never needed


def test_a_screen_failure_keeps_the_candidate_marked_unchecked():
    shorts = _shorts(2)

    def screen(short):
        raise RuntimeError("boom")
    kept, _ = cs.pick_clean(shorts, [1, 0], "v.mp4", 1, screen=screen)
    assert kept == [1] and shorts[1]["screen"]["flagged"] is None


def test_all_flagged_renders_nothing_rather_than_a_smoker():
    shorts = _shorts(3)
    kept, _ = cs.pick_clean(shorts, [0, 1, 2], "v.mp4", 2,
                            screen=lambda s: ({"flagged": True, "at": [], "what": ""}, []))
    assert kept == []


def test_parse_coerces_the_model_answer():
    times = [1.0, 3.0, 5.0]
    out = cs._parse({"smoking": True, "frames": [2, "3", 9, 2, "x"], "what": " a  vape " * 40},
                    3, times)
    assert out["flagged"] is True and out["at"] == [3.0, 5.0]
    assert len(out["what"]) <= cs.WHAT_MAX_CHARS
    assert cs._parse({"smoking": "yes", "frames": [1]}, 3, times)["flagged"] is False
    assert cs._parse({"smoking": False, "frames": [1]}, 3, times)["at"] == []


def test_drug_talk_alone_flags_the_clip():
    out = cs._parse({"smoking": False, "frames": [1], "drug_talk": True, "what": "bong story"},
                    3, [1.0, 2.0, 3.0])
    assert out["flagged"] is True and out["talk"] is True and out["seen"] is False
    assert out["at"] == []
    assert cs._parse({"smoking": False, "drug_talk": "true"}, 1, [0.0])["flagged"] is False


def test_prompt_carries_the_clip_talk_and_copy():
    p = cs.build_prompt(4, "[0.0s] the lost art", "Gravity bong", "hook here")
    assert "the lost art" in p and "Gravity bong" in p and "hook here" in p
    assert "(no speech)" in cs.build_prompt(4)


def test_either_pass_flagging_flags_the_clip():
    clean = {"flagged": False, "seen": False, "talk": False, "at": [], "what": "ok"}
    puff = {"flagged": True, "seen": True, "talk": False, "at": [7.0, 3.0], "what": "vape"}
    out = cs.merge([clean, puff])
    assert out["flagged"] is True and out["seen"] is True and out["at"] == [3.0, 7.0]
    assert out["what"] == "vape" and out["passes"] == 2
    assert cs.merge([clean, clean])["flagged"] is False



def test_seen_only_becomes_gameplay_only_when_enabled(monkeypatch):
    shorts = _shorts(3)
    verdicts = {0: {"flagged": True, "seen": True, "talk": False, "at": [2.0], "what": "dab"},
                1: {"flagged": True, "seen": True, "talk": True, "at": [2.0], "what": "dab"},
                2: {"flagged": False, "seen": False, "talk": False, "at": [], "what": ""}}

    def screen(short):
        return dict(verdicts[short["candidate_index"] - 1]), []
    kept, _ = cs.pick_clean(shorts, [0, 1, 2], "v.mp4", 3, screen=screen)
    assert kept == [2]                                # off: skipped as before
    monkeypatch.setenv("SCREEN_GAMEPLAY_ONLY", "1")
    kept, _ = cs.pick_clean(shorts, [0, 1, 2], "v.mp4", 3, screen=screen)
    assert kept == [0, 2] and shorts[0]["screen"]["gameplay_only"] is True
    assert "gameplay_only" not in shorts[1]["screen"]  # drug talk: still skipped



def test_mask_hides_crude_words_only():
    assert cs.mask("show some titty money, fucking shit") == "show some t**** money, f****** s***"
    assert cs.mask("a classic assassin pass") == "a classic assassin pass"
    assert cs.is_crude("EVERY DEATH = DAB") and not cs.is_crude("Feed my children")


def test_clean_copy_rewrites_and_masks_what_the_rewrite_left():
    short = {"start": 0, "end": 30, "viral_hook_text": "Show some titty money!",
             "video_title_for_youtube_short": "I needed that money in GTA",
             "video_description_for_tiktok": "Robbery gone wrong #gta"}
    seen = []

    def rewrite(prompt):
        seen.append(prompt)
        return {"hook": "Pay up or else!", "title": "I needed that money in GTA",
                "tiktok_description": "Robbery gone shit #gta", "youtube_description": "x"}
    changed, costs = cs.clean_copy(short, rewrite=rewrite)
    assert changed == ["viral_hook_text", "video_description_for_tiktok"] and costs == []
    assert short["viral_hook_text"] == "Pay up or else!"
    assert short["video_description_for_tiktok"] == "Robbery gone s*** #gta"
    assert short["copy_screen"]["was"]["viral_hook_text"] == "Show some titty money!"
    assert "titty" in seen[0] and "brand-safe" in seen[0]
    assert "video_description_for_youtube_short" not in short    # never adds a field


def test_a_failed_copy_check_still_masks():
    short = {"viral_hook_text": "What the fuck"}

    def boom(_prompt):
        raise RuntimeError("down")
    cs.clean_all([short], [0], rewrite=boom)
    assert short["viral_hook_text"] == "What the f***"
