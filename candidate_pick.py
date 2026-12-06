"""Re-render chosen candidates of an earlier run, without picking again.

The Shorts runner renders the top N rated candidates of one analysis. The
picking is stochastic (a vision pass, a rater), so "render #9 instead of #3"
or "#3, but from 98 s to 136 s" cannot be had by running again. Instead the
runner copies an earlier run's candidates into the new job (``--from``) and
names the ones to render (``--pick``); main.py then skips the analysis and
the rating and renders exactly those, in that order.

``RENDER_PICK`` grammar: a comma list of candidate numbers, each optionally
with its own span in seconds of the source, e.g. ``1,9,3@98-136``.

Everything read back from the earlier job is data: candidate fields are kept
as they were, but the numbers main.py cuts with (start, end, candidate_index)
are checked as numbers and spans are held inside the source.
"""
import json
import math
import os
import re

CANDIDATES_ENV = "CANDIDATES_FROM"
PICK_ENV = "RENDER_PICK"
FRAMING_ENV = "FRAMING"
MAX_PICK = 20

_ITEM = re.compile(r"^\s*(\d{1,4})\s*(?:@\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?))?\s*$")


def parse_pick(text):
    """``"1,9,3@98-136"`` -> ``[(1, None, None), (9, None, None),
    (3, 98.0, 136.0)]``. Raises ValueError on anything else, a repeated
    number, an empty or backwards span, or more than MAX_PICK items."""
    out, seen = [], set()
    for part in str(text or "").split(","):
        if not part.strip():
            continue
        m = _ITEM.match(part)
        if not m:
            raise ValueError(f"bad pick {part.strip()!r}: use N or N@START-END")
        k = int(m.group(1))
        if k < 1 or k in seen:
            raise ValueError(f"bad pick {part.strip()!r}: candidate numbers start at 1, once each")
        start = float(m.group(2)) if m.group(2) else None
        end = float(m.group(3)) if m.group(3) else None
        if start is not None and end <= start:
            raise ValueError(f"bad pick {part.strip()!r}: the span ends before it starts")
        seen.add(k)
        out.append((k, start, end))
    if not out:
        raise ValueError("empty pick")
    if len(out) > MAX_PICK:
        raise ValueError(f"at most {MAX_PICK} picks")
    return out


def _number(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def clean_candidates(data):
    """The candidates of an earlier job's metadata (its ``candidates``, else
    its ``shorts``) that carry a usable candidate number and span. Each is a
    copy; earlier render results (rank, file names) are dropped."""
    if not isinstance(data, dict):
        return []
    raw = data.get("candidates")
    if not isinstance(raw, list) or not raw:
        raw = data.get("shorts") if isinstance(data.get("shorts"), list) else []
    out = []
    for i, c in enumerate(raw):
        if not isinstance(c, dict):
            continue
        k, s, e = _number(c.get("candidate_index", i + 1)), _number(c.get("start")), _number(c.get("end"))
        if k is None or s is None or e is None or e <= s or s < 0 or k != int(k):
            continue
        c = {key: v for key, v in c.items()
             if key not in ("rank", "rank_score", "below_floor", "file", "video_url")}
        c["candidate_index"], c["start"], c["end"] = int(k), s, e
        out.append(c)
    return out


def load_candidates(path):
    """clean_candidates of the JSON file at ``path``; [] when unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            return clean_candidates(json.load(f))
    except (OSError, ValueError):
        return []


def apply_pick(candidates, pick, duration):
    """Indexes into ``candidates`` in pick order, each span override written
    on its candidate (clamped to ``duration``; the old span kept as
    ``span_before_pick``). Raises ValueError naming a number that is not
    there."""
    by_number = {c["candidate_index"]: i for i, c in enumerate(candidates)}
    order = []
    for k, start, end in pick:
        if k not in by_number:
            raise ValueError(f"candidate #{k} is not in the earlier run "
                             f"(it has {len(candidates)})")
        i = by_number[k]
        if start is not None:
            c = candidates[i]
            limit = float(duration) if duration else end
            s, e = max(0.0, min(start, limit)), max(0.0, min(end, limit))
            if e <= s:
                raise ValueError(f"candidate #{k}: span {start:g}-{end:g} is outside the video")
            c["span_before_pick"] = [c["start"], c["end"]]
            c["start"], c["end"] = round(s, 3), round(e, 3)
        order.append(i)
    return order


def from_env(duration):
    """``(candidates, order)`` when CANDIDATES_FROM and RENDER_PICK are set,
    else None. Raises ValueError on a bad pick or an empty candidates file:
    a re-render that quietly fell back to a fresh analysis would render
    something nobody chose."""
    path = os.environ.get(CANDIDATES_ENV, "").strip()
    spec = os.environ.get(PICK_ENV, "").strip()
    if not path and not spec:
        return None
    if not (path and spec):
        raise ValueError(f"{CANDIDATES_ENV} and {PICK_ENV} go together")
    candidates = load_candidates(path)
    if not candidates:
        raise ValueError(f"no usable candidates in {os.path.basename(path)}")
    return candidates, apply_pick(candidates, parse_pick(spec), duration)


def forced_strategy():
    """FRAMING=whole: every scene keeps the whole source frame (the blurred
    background layout, GENERAL) instead of a crop that follows a person. For
    sources whose own on-screen text a crop would cut. Else None."""
    return "GENERAL" if os.environ.get(FRAMING_ENV, "").strip().lower() == "whole" else None
