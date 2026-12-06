import json

import pytest

import candidate_pick as cp


def test_parse_pick_numbers_and_spans():
    assert cp.parse_pick("1, 9,3@98-136") == [(1, None, None), (9, None, None),
                                               (3, 98.0, 136.0)]
    assert cp.parse_pick("2@10.5-40") == [(2, 10.5, 40.0)]


@pytest.mark.parametrize("bad", ["", "0", "1,1", "a", "3@40-10", "3@5", "1;2",
                                 ",".join(str(i) for i in range(1, 23))])
def test_parse_pick_refuses(bad):
    with pytest.raises(ValueError):
        cp.parse_pick(bad)


def test_clean_candidates_keeps_usable_and_drops_render_fields():
    data = {"candidates": [
        {"candidate_index": 1, "start": 5, "end": 30, "rank": 2, "file": "x.mp4",
         "viral_hook_text": "Hook"},
        {"candidate_index": "2", "start": "a", "end": 9},
        {"candidate_index": 3, "start": 40, "end": 20},
        {"candidate_index": 4.5, "start": 1, "end": 2},
        "junk",
        {"candidate_index": 5, "start": 50.0, "end": 80.0},
    ]}
    out = cp.clean_candidates(data)
    assert [c["candidate_index"] for c in out] == [1, 5]
    assert "rank" not in out[0] and "file" not in out[0]
    assert out[0]["viral_hook_text"] == "Hook"
    assert cp.clean_candidates({"shorts": [{"start": 1, "end": 9}]})[0]["candidate_index"] == 1
    assert cp.clean_candidates(None) == []


def test_apply_pick_orders_and_overrides_span():
    cands = [{"candidate_index": k, "start": 10.0 * k, "end": 10.0 * k + 20}
             for k in (1, 3, 9)]
    order = cp.apply_pick(cands, [(9, None, None), (3, 98, 136)], duration=120)
    assert order == [2, 1]
    assert cands[1]["start"] == 98 and cands[1]["end"] == 120
    assert cands[1]["span_before_pick"] == [30.0, 50.0]
    with pytest.raises(ValueError):
        cp.apply_pick(cands, [(7, None, None)], duration=120)
    with pytest.raises(ValueError):
        cp.apply_pick(cands, [(1, 130, 140)], duration=120)


def test_from_env(tmp_path, monkeypatch):
    monkeypatch.delenv(cp.CANDIDATES_ENV, raising=False)
    monkeypatch.delenv(cp.PICK_ENV, raising=False)
    assert cp.from_env(100) is None
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"candidates": [
        {"candidate_index": 1, "start": 0, "end": 20},
        {"candidate_index": 2, "start": 30, "end": 50}]}), encoding="utf-8")
    monkeypatch.setenv(cp.CANDIDATES_ENV, str(path))
    with pytest.raises(ValueError):
        cp.from_env(100)                      # one without the other
    monkeypatch.setenv(cp.PICK_ENV, "2,1")
    cands, order = cp.from_env(100)
    assert [cands[k]["candidate_index"] for k in order] == [2, 1]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        cp.from_env(100)


def test_forced_strategy(monkeypatch):
    monkeypatch.delenv(cp.FRAMING_ENV, raising=False)
    assert cp.forced_strategy() is None
    monkeypatch.setenv(cp.FRAMING_ENV, "Whole")
    assert cp.forced_strategy() == "GENERAL"
    monkeypatch.setenv(cp.FRAMING_ENV, "auto")
    assert cp.forced_strategy() is None
