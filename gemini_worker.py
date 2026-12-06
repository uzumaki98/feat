import argparse
import json
import mimetypes
import os
import re
import sys
from typing import List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel

from clip_selection import (clip_count_targets, clip_duration_bounds,
                            lookup_model_prices)

load_dotenv()


# --- Structured output schemas (passed as response_schema so the API
# --- guarantees the format instead of us repairing free-form JSON). ---

class ScoredWindowModel(BaseModel):
    id: str
    start: float
    end: float
    score: int
    reason: str


class ScoreResponse(BaseModel):
    windows: List[ScoredWindowModel]


class DetailClipModel(BaseModel):
    start: float
    end: float
    source_window_id: str
    predicted_score: int
    video_description_for_tiktok: str
    video_description_for_instagram: str
    video_title_for_youtube_short: str
    viral_hook_text: str
    # One sentence on what makes THIS moment a clip, shown under the score in
    # the dashboard. Defaulted so a small local model that skips it does not
    # fail schema validation and lose the clip.
    why: str = ""
    # Publish-ready YouTube Shorts copy. Defaulted for the same reason as
    # `why`; normalize_youtube_copy() fills and repairs both in code.
    video_description_for_youtube_short: str = ""
    youtube_hashtags: List[str] = []


class DetailResponse(BaseModel):
    shorts: List[DetailClipModel]


# Visual (no-transcript) clip selection: Gemini watches a silent video and
# picks moments from the imagery. Same output shape as DetailClipModel minus
# the transcript-only source_window_id.
class VisualClipModel(BaseModel):
    start: float
    end: float
    predicted_score: int
    video_description_for_tiktok: str
    video_description_for_instagram: str
    video_title_for_youtube_short: str
    viral_hook_text: str
    video_description_for_youtube_short: str = ""
    youtube_hashtags: List[str] = []


class VisualResponse(BaseModel):
    shorts: List[VisualClipModel]


# --- YouTube Shorts copy: the model's output is not trusted, so the title,
# --- description and hashtags are made safe and consistent in code. ---

YT_TITLE_MAX_CHARS = 100          # YouTube's hard limit on titles
YT_DESCRIPTION_MAX_BYTES = 5000   # YouTube's hard limit (UTF-8 bytes)
YT_TOPICAL_TAGS_MAX = 5           # plus "#Shorts" = 6 tags at most
YT_SHORTS_TAG = "#Shorts"
_YT_TAG_MAX_CHARS = 50
_YT_TAG_RE = re.compile(r"#\w+")
_YT_TAG_FULL_RE = re.compile(r"#\w{1,%d}" % _YT_TAG_MAX_CHARS)
# YouTube's API rejects titles/descriptions containing angle brackets.
_YT_FORBIDDEN = str.maketrans("", "", "<>")


def _yt_text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return value.translate(_YT_FORBIDDEN).strip()


def _yt_clean_tag(raw) -> Optional[str]:
    """One hashtag in canonical form, or None when it cannot be one."""
    tag = _yt_text(raw)
    if not tag:
        return None
    if not tag.startswith("#"):
        tag = "#" + tag
    if not _YT_TAG_FULL_RE.fullmatch(tag):
        return None  # spaces, punctuation, a bare "#", or too long
    body = tag[1:]
    if not re.search(r"[^\W\d_]", body):
        return None  # digits/underscores only: not a topic
    if body.lower() == "shorts":
        return YT_SHORTS_TAG
    return tag


def _yt_tag_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        # A model that returns "#a #b, #c" instead of a list.
        return [p for p in re.split(r"[\s,]+", value) if p]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _yt_trim_bytes(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max(max_bytes, 0)].decode("utf-8", "ignore").rstrip()


def normalize_youtube_copy(clip: dict) -> dict:
    """Make a clip's YouTube Shorts copy publish-safe. Mutates and returns ``clip``.

    - ``video_title_for_youtube_short``: string, no ``<``/``>``, whitespace
      collapsed, at most 100 chars; falls back to ``viral_hook_text`` if empty.
    - ``youtube_hashtags``: taken from the list (or derived from the
      description when the list is empty), each a single ``#word`` token,
      deduped case-insensitively, at most 5 topical tags, always ending with
      ``#Shorts``.
    - ``video_description_for_youtube_short``: falls back to the title when
      empty, gets any tag from the list it does not already contain appended
      (so it always carries ``#Shorts``), and fits YouTube's 5000-byte limit.

    Idempotent: running it on its own output changes nothing. A non-dict is
    returned untouched.
    """
    if not isinstance(clip, dict):
        return clip

    title = " ".join(_yt_text(clip.get("video_title_for_youtube_short")).split())
    if not title:
        title = " ".join(_yt_text(clip.get("viral_hook_text")).split())
    title = title[:YT_TITLE_MAX_CHARS].rstrip()

    description = _yt_text(clip.get("video_description_for_youtube_short"))
    if not description:
        description = title

    raw_tags = _yt_tag_list(clip.get("youtube_hashtags"))
    if not any(_yt_clean_tag(t) for t in raw_tags):
        raw_tags = _YT_TAG_RE.findall(description)

    topical: List[str] = []
    seen = {YT_SHORTS_TAG.lower()}
    for raw in raw_tags:
        tag = _yt_clean_tag(raw)
        if tag is None or tag.lower() in seen:
            continue
        seen.add(tag.lower())
        topical.append(tag)
        if len(topical) >= YT_TOPICAL_TAGS_MAX:
            break
    tags = topical + [YT_SHORTS_TAG]

    def _with_missing_tags(text: str) -> str:
        present = {t.lower() for t in _YT_TAG_RE.findall(text)}
        missing = [t for t in tags if t.lower() not in present]
        return (text.rstrip() + " " + " ".join(missing)).strip() if missing else text

    out = _with_missing_tags(description)
    if len(out.encode("utf-8")) > YT_DESCRIPTION_MAX_BYTES:
        # Trim the text with room for every tag, so the limit can never cost
        # #Shorts and a second pass finds nothing to append or trim.
        reserve = len((" " + " ".join(tags)).encode("utf-8"))
        out = _with_missing_tags(
            _yt_trim_bytes(description, YT_DESCRIPTION_MAX_BYTES - reserve))
    description = out

    clip["video_title_for_youtube_short"] = title
    clip["video_description_for_youtube_short"] = description
    clip["youtube_hashtags"] = tags
    return clip


VISUAL_PROMPT_TEMPLATE = """
You are a senior short-form video editor. This video has little or no usable
speech — judge it by what you SEE (and the game sound you hear: crashes,
explosions, screams). Watch the whole thing and pick the {min_clips}–{max_clips} MOST engaging
visual moments for TikTok / Reels / Shorts (action, reveals, transformations,
striking or funny shots, satisfying payoffs, dramatic movement).

STORY RULES:
- Each clip is ONE self-contained micro-story a cold viewer understands with
  no other context: a quick setup, escalation, then the payoff (the crash,
  the fail, the twist).
- Open ON MOVEMENT: the first frame already has something happening. Never
  open on a character standing still, a menu, a loading screen or calm driving.
- End ON THE PAYOFF: the clip ends within about a second after the peak
  moment lands, never trailing into calm aftermath, a menu or an outro.
- Skip intros, outros, "subscribe" or "next video" talk, and stretches where
  nothing happens.

TIME CONTRACT — STRICT:
- Timestamps in ABSOLUTE SECONDS from the start (usable with ffmpeg -ss/-to).
- Only numbers with up to 3 decimals (e.g. 0, 12.5, 47.250).
- 0 <= start < end <= {video_duration}.
- Each clip {min_secs:g} to {max_secs:g} seconds long. If the whole video is
  shorter than {min_secs:g}s, return one clip spanning the full video.
- Cut on visual scene changes, never mid-motion.

For each clip write catchy copy in {language} (a scroll-stopping hook, a TikTok
and an Instagram description, and a YouTube title ≤100 chars). Order clips best
to worst by how likely they are to stop a viewer scrolling.

YouTube Shorts copy, also in {language}:
- `video_description_for_youtube_short`: 1-2 sentences that tease the payoff
  without spoiling it, then 3-5 topical hashtags, always ending with #Shorts.
  Max ~300 characters.
- `youtube_hashtags`: the same 3-5 topical hashtags plus "#Shorts", each
  starting with "#" and with no spaces inside a tag.
"""


# A stretch of a gaming livestream, watched (STREAM_VISION=1): the text
# passes picked the game's scripted dialogue, because it reads best, so on a
# stream the clips are picked by watching the stretches the text shortlisted.
# Same placeholders and response as VISUAL_PROMPT_TEMPLATE; the streamer's
# own lines (webcam mouth activity, streamer_signals) are appended per stretch.
STREAM_VISUAL_PROMPT_TEMPLATE = """
You are a senior short-form editor for a gaming channel. This video is ONE
stretch of a recorded livestream: gameplay with the streamer's webcam overlay.
Watch all of it (and listen) and pick the {min_clips}–{max_clips} best moments
for YouTube Shorts / TikTok / Reels, or fewer if nothing here is worth it.

WHAT MAKES A GOOD CLIP:
- Live gameplay where something HAPPENS: a chase, a fight, a crash, a fail, a
  clutch play, a near miss, a funny glitch or physics, a surprising outcome.
- The streamer's own big reaction to what just happened on screen (laughing,
  shouting, a great line about it), ideally together with the action.

NEVER PICK:
- Scripted cutscenes (no HUD, cinematic camera, characters acting out a
  scene), even when the dialogue is dramatic: that is the game's content,
  not the stream's.
- Menus, maps, loading screens, calm walking or driving where nothing happens,
  the streamer talking to chat about something unrelated to the screen.

STORY RULES:
- ONE self-contained micro-story a cold viewer gets with no context: a quick
  setup, escalation, then the payoff (the crash, the kill, the fail, the
  reaction).
- Open ON MOVEMENT: the first frame already has action. End within about a
  second after the payoff lands.

TIME CONTRACT — STRICT:
- Timestamps in ABSOLUTE SECONDS from the start of THIS video (usable with
  ffmpeg -ss/-to). Only numbers with up to 3 decimals.
- 0 <= start < end <= {video_duration}.
- Each clip {min_secs:g} to {max_secs:g} seconds long.
- Cut on visual scene changes, never mid-motion.

COPY, in {language}:
- `viral_hook_text`: 3-5 words naming what HAPPENS ON SCREEN (the action or
  the reaction), never the plot of a cutscene and never something that does
  not happen.
- A TikTok and an Instagram description, and a YouTube title ≤ 45 chars.
- `video_description_for_youtube_short`: 1-2 sentences teasing the payoff,
  then 2 topical hashtags and #Shorts. `youtube_hashtags`: those tags plus
  "#Shorts".
Order clips best to worst by how likely they are to stop a viewer scrolling.
"""


# Grounded rewrite of hook + title for a clip whose meaning lives on screen
# (SCREENCAST / WIDE / INSET stretches): the detail pass never saw a frame,
# so its hook summarises the topic instead of naming what is being shown.
class GroundedHook(BaseModel):
    on_screen: str
    viral_hook_text: str
    video_title_for_youtube_short: str


GROUNDED_HOOK_PROMPT = """
These frames come from ONE short clip (the whole clip, in order) and the
transcript below is exactly what is said during it. Most of this clip's
meaning is on the screen, not in the face.

1. `on_screen`: one line naming what is shown — the app, window, product,
   document, code, chart or on-screen text — as specifically as the frames
   allow (read visible titles and labels).
2. `viral_hook_text`: max 10 words, in TRANSCRIPT_LANGUAGE. It MUST mention
   the thing you named in `on_screen` (or the action being done to it: set
   up, connect, compare, fix, type) AND keep the strongest concrete fact of
   the clip: a number, a multiplier, a price, a name ("7x faster", "$136 a
   month", "3,400 stars") from the transcript or the current hook. Never a
   summary of the video's general topic, never a slogan that would fit any
   clip of this video, never drop a figure for a vaguer phrase.
3. `video_title_for_youtube_short`: max 100 chars, same rule, in
   TRANSCRIPT_LANGUAGE, no fake claims.

The current hook and title below were written WITHOUT seeing the frames and
are the kind of topic summary you must replace. Do not reuse their wording.

TRANSCRIPT_LANGUAGE: {language}
CURRENT_HOOK (to replace): {current_hook}
CURRENT_TITLE (to replace): {current_title}
TRANSCRIPT:
{transcript}

Return only:
{{"on_screen": "<one line>", "viral_hook_text": "<max 10 words>", "video_title_for_youtube_short": "<max 100 chars>"}}
"""


class LayoutChoice(BaseModel):
    layout: str
    confidence: float
    why: str


# Scored 94/92/96% over the 48-clip corpus against hand-checked labels, with
# 0-1 false positives out of the 28 clips that must not be touched. Do not
# reword casually: the wins come from the explicit "none is usually right"
# instruction and from naming the exact decorations (corner bugs, score
# counters, subtitles) that four earlier attempts kept mistaking for content.
LAYOUT_CHOICE_PROMPT = """
These frames are sampled at regular intervals from a single landscape video.
You are choosing how to re-frame that video into a vertical 9:16 clip.

Pick ONE layout:

- "none": crop to the speaker and fill the frame. This is the RIGHT answer for
  ordinary talking heads, interviews shot in close-up, b-roll, sport, action,
  music, and any footage whose meaning survives a centre crop. Corner logos,
  score bugs, subscriber counters, lower-thirds and burned-in subtitles do NOT
  change this: they are decoration, and losing them costs nothing.
- "screencast": keep the screen. ONLY when the video is built around a screen
  recording, slides, a spreadsheet, a chart or a map that the viewer must read
  to follow it. If you cannot read words or numbers off the screen that matter
  to the point being made, it is not this.
  (A "camera_inset" option was added here and removed on 31-jul-2026. Whether a
  webcam is composited into a corner of that screen is not something the model
  can see: on the five clips that have one it answered "screencast" every time,
  in both runs, while overall accuracy fell from 92% to 83-85%. camera_inset.py
  finds the same five geometrically with no false positives, so that question is
  answered downstream instead of being asked here.)
- "split": stack two people. ONLY when two people are visible IN THE SAME SHOT
  at the same time in most frames, talking to each other. Frames that alternate
  between one-person close-ups are NOT this, however many people appear.

"none" is by far the most common correct answer. Choose anything else only if
you would defend it to an editor. If you are unsure, answer "none".

confidence is 0..1. why is at most 12 words.
"""


class ShotContentModel(BaseModel):
    shot: int
    kind: str
    focus_left: float
    focus_right: float
    presenter_cam: bool


class ShotContentResponse(BaseModel):
    shots: List[ShotContentModel]


# One still per SHOT of a clip, asked as a closed choice (same lesson as
# LAYOUT_CHOICE_PROMPT: a decision between named options is stable, a free
# measurement is not). It replaced a whole-video prompt that asked for time
# ranges and a width_fraction: that one uploaded the source (a 37-min 1440p
# tutorial is ~670k tokens and a GB-sized upload to get a few numbers back) and
# was never actually called by the pipeline. The focus box is the one number
# still asked for, and it only positions a crop: being 10% off moves the window
# a little, it never changes which layout a shot gets. presenter_cam is the one
# yes/no that gates the per-scene inset (camera_inset.detect_in_scene): without
# it, any small still face or body on a screen was enlarged as the presenter.
SHOT_CONTENT_PROMPT = """
Each image is one shot from the same landscape video, in order, numbered from 0.
The video is being re-framed to a vertical 9:16 clip, and the person who uploaded
it told us it is a screen-based video (a tutorial, a demo, slides).

For EVERY image return one entry with its shot number and a kind:

- "screen": a screen recording, app window, web page, document, spreadsheet,
  slide or code editor fills most of the picture. A webcam bubble or small video
  of the presenter laid over it still makes it "screen". So does a person who
  only appears INSIDE the app (a video being edited, a webcam preview on a page).
- "beside": a chart, slide or screen takes part of the picture and a person
  filmed by a camera stands or sits beside it, each in their own area.
- "camera": camera footage. A person talking to the camera, people, a room,
  b-roll, products, landscapes. Logos, lower-thirds, subtitles or a title card
  over camera footage are still "camera".

focus_left and focus_right (0..1, fractions of the image width) bound the part
of the picture a viewer must READ to follow the shot: the document page, the
web page column, the canvas, the active window or code. Include any webcam
bubble or video of the presenter laid over the screen, and any text paragraph
in full: the box must not cut a face or a line of text. Leave out toolbars, side
panels, browser tabs, docks, desktop wallpaper and empty margins. If the whole
width matters (a full spreadsheet, a full-width slide) answer 0 and 1. For
"camera" answer 0 and 1.

presenter_cam is true only for a "screen" shot with a LIVE webcam window of the
person narrating the video laid over the screen (a bubble, a box, a Loom or
QuickTime window). It is false for everything else, including a person who is
part of the content: a photo or illustration on a slide, a thumbnail or cover
art, a video playing or being edited inside the app, a game character, a
person in a web page. When unsure, answer false. For "beside" and "camera"
answer false.
"""


def _configure_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if not stream or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _log(message: str) -> None:
    stream = sys.stdout
    text = str(message)
    try:
        stream.write(text + "\n")
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        stream.write(safe_text + "\n")
    stream.flush()

SCORE_PROMPT_TEMPLATE = """
You are a senior short-form video strategist.
RANK these candidate windows by how well each would work as a standalone short.

Rules:
- Return only valid JSON.
- Score EVERY window in this batch: exactly one entry per input window, with
  the id you were given. Do not drop the weak ones — say they are weak.
- `score` must be an integer from 0 to 100, and the ranking is what matters:
  use the whole range instead of clustering. Most windows of a normal video
  are not clippable, so reserve 70+ for the ones that pass the test below,
  and put weak filler, housekeeping, outros, rambling transitions and
  low-signal padding under 30 even when the topic is interesting.
- THE 2-SECOND TEST is the main criterion: would the first 2 seconds of this
  moment force a cold viewer (no context) to keep watching? Windows that only
  work with prior context score low.
- Prefer windows with strong hooks, conflict, surprise, outrage, emotion,
  novelty, big numbers, or a clear payoff.
- A window may carry `viewers_clipped` / `viewer_clip_views`: the stream's own
  live viewers clipped that stretch themselves. That is strong evidence the
  moment lands even when the transcript looks thin (a chase, a crash, a scream),
  so weigh it up; the window still has to make sense to a cold viewer.

TRANSCRIPT_LANGUAGE: {language}
VIDEO_DURATION_SECONDS: {video_duration}
WINDOWS_JSON:
{windows_json}

Return only:
{{
  "windows": [
    {{
      "id": "<window id>",
      "start": <number>,
      "end": <number>,
      "score": <integer 0-100>,
      "reason": "<very short reason>"
    }}
  ]
}}
"""

DETAIL_PROMPT_TEMPLATE = """
You are a senior short-form video editor and viral copywriter.
Choose the BEST short clips from these shortlisted candidate windows.

CLIP RULES:
- Return only valid JSON.
- Each clip must be {min_secs:g} to {max_secs:g} seconds long, in absolute seconds from the start of the source video.
- Stay within the candidate window boundaries.
- THE 2-SECOND RULE: the clip MUST open on its strongest moment. If the first
  2 seconds would not stop a cold viewer from scrolling, move the start or skip the clip.
- Start slightly before the hook and end within about a second after the
  payoff lands: never trail into calm aftermath, small talk or an outro.
- Open at the start of a sentence or on an action beat, never mid-sentence
  and never on "but", "and", "so" or "because".
- When a window has `viewer_moments` ([start, end] stretches the stream's
  viewers clipped), the best clip of that window should cover the strongest
  of them, opening a few seconds before it so the moment has its setup.
- Do not cut in the middle of a word or phrase.
- No generic intros/outros unless they are the hook.
- STANDS ALONE: the clip must make sense to someone who has seen nothing else.
  If it opens on a pronoun, a "that", a "so anyway", or an answer whose question
  was asked earlier, move the start back to where the idea begins or skip it.
  A brilliant moment that needs the previous five minutes is not a clip.
  Fix this by moving the START earlier, never by cutting the ending short: a
  clip that loses its payoff to gain context has traded down.
- HOW MANY: return {min_clips} to {max_clips} clips. Work through EVERY candidate
  window — they were already scored as the best moments in the video, so a window
  that yields nothing should be the exception, not the norm. Two or three clips
  from one window are fine when they are genuinely different moments. The rules
  above let you skip a weak clip; they are not a licence to return one clip and
  stop. Only fall short of {min_clips} when the material truly does not hold
  them, and never pad with a clip you would not publish yourself.
- DIVERSITY: never return two clips that make the same point, tell the same
  story, or land the same joke — even across different windows. Pick the
  stronger one and drop the other. Two clips on the same broad topic are fine
  as long as each lands its own moment.

HOOK PLAYBOOK — pick the strongest fitting pattern for `viral_hook_text` (max 10 words):
- Open question: "Why does everyone get this wrong?"
- Hot take / controversy: "Stop doing this. Seriously."
- Number / fact shock: "97% of people miss this."
- Story loop: "This one email almost ruined me."
- POV / pattern interrupt: "POV: you finally understand it."
(These are English PATTERNS — always write the actual hook in TRANSCRIPT_LANGUAGE.)
- ABOUT THIS MOMENT, NOT THE VIDEO: the hook and the title name the concrete
  thing that happens inside this clip — the tool being set up, the action,
  the number, the claim, the name. A line that could sit on any clip of this
  video ("I automated my clips with AI") is wrong. If nothing concrete can be
  named, quote the clip's strongest sentence instead of summarising the topic.

COPY RULES — ALL text fields (descriptions, title, hook) MUST be written in TRANSCRIPT_LANGUAGE ({language}):
- Descriptions (TikTok + Instagram): 1-2 punchy sentences that tease the payoff
  without spoiling it, then 3-5 topically relevant hashtags. No generic hashtag spam.
- `video_title_for_youtube_short`: max 100 chars, curiosity-driven, no fake claims.
- `video_description_for_youtube_short`: 1-2 sentences that tease the payoff
  without spoiling it, then 3-5 topical hashtags, always ending with #Shorts.
  Max ~300 characters.
- `youtube_hashtags`: the same 3-5 topical hashtags plus "#Shorts", each
  starting with "#" and with no spaces inside a tag.
- `predicted_score`: honest 0-100 estimate of viral potential.
- `why`: one sentence, max 20 words, naming what makes THIS moment worth a
  clip — the specific hook, claim, number or payoff, not the topic.

TRANSCRIPT_LANGUAGE: {language}
VIDEO_DURATION_SECONDS: {video_duration}
CANDIDATE_WINDOWS_JSON:
{windows_json}

Return only:
{{
  "shorts": [
    {{
      "start": <number>,
      "end": <number>,
      "source_window_id": "<window id>",
      "predicted_score": <integer 0-100>,
      "video_description_for_tiktok": "<description + hashtags>",
      "video_description_for_instagram": "<description + hashtags>",
      "video_title_for_youtube_short": "<title max 100 chars>",
      "video_description_for_youtube_short": "<1-2 sentences + 3-5 hashtags, ending with #Shorts>",
      "youtube_hashtags": ["#topic", "#topic", "#topic", "#Shorts"],
      "viral_hook_text": "<short overlay max 10 words>",
      "why": "<one sentence, max 20 words>"
    }}
  ]
}}
"""


def _strip_code_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _extract_json_candidate(text: str) -> str:
    cleaned = _strip_code_fences(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start:end + 1]
    return cleaned


def _escape_invalid_unicode_escapes(text: str) -> str:
    chars = []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text) and text[i + 1] == "u":
            hex_digits = text[i + 2:i + 6]
            if len(hex_digits) < 4 or any(ch not in "0123456789abcdefABCDEF" for ch in hex_digits):
                chars.append("\\\\u")
                i += 2
                continue
        chars.append(text[i])
        i += 1
    return "".join(chars)


def _parse_json_response_text(text: str) -> dict:
    if not text:
        raise ValueError("Gemini returned an empty response body.")
    candidate = _extract_json_candidate(text).replace("\x00", "").strip()
    if not candidate:
        raise ValueError("Gemini response did not contain a JSON object.")
    parse_attempts = [candidate]
    sanitized_candidate = _escape_invalid_unicode_escapes(candidate)
    if sanitized_candidate != candidate:
        parse_attempts.append(sanitized_candidate)
    last_error: Optional[Exception] = None
    for parse_candidate in parse_attempts:
        try:
            return json.loads(parse_candidate)
        except json.JSONDecodeError as e:
            last_error = e
    raise ValueError(f"Failed to parse Gemini JSON response: {last_error}")


def upload_media(client, path, mime_type=None):
    """Upload a local file to the Gemini Files API, by handle and never by path.

    Handed a path, the SDK copies ``os.path.basename(path)`` verbatim into the
    ``X-Goog-Upload-File-Name`` header, and httpx encodes header values as
    ASCII. The downloaded source is named after the video's title, so every
    video whose title is written in Japanese, Cyrillic, Arabic or Greek died
    before a byte left the container with ``'ascii' codec can't encode
    characters in position 0-4`` (prod, 20-sep-2026) — on the three stages
    that upload the whole file: the silent-footage vision pass, the screencast
    detector and the AI editor. Passing an open handle skips that header
    entirely; the readable name still travels as ``display_name``, which goes
    in the JSON body and is UTF-8 all the way.
    """
    guessed = mime_type or mimetypes.guess_type(path)[0] or ""
    # Every caller uploads the source video; an extension the stdlib does not
    # know (or knows as octet-stream) must not reach the API as a type it
    # refuses, so fall back to the container the pipeline always writes.
    if not guessed.startswith(("video/", "audio/", "image/")):
        guessed = "video/mp4"
    with open(path, "rb") as fh:
        return client.files.upload(
            file=fh,
            config={"mime_type": guessed,
                    "display_name": os.path.basename(path)},
        )


class GeminiBlockedError(ValueError):
    """The API refused the request for content-policy reasons.

    Deterministic: the same payload is rejected every time (verified in prod,
    23-jul-2026 — a stand-up video came back PROHIBITED_CONTENT in ~300ms on
    every attempt), and BLOCK_NONE safety settings do NOT lift it. Retrying is
    pointless, so callers must fail fast with a message that tells the user the
    video's content is the problem, not the service."""


_BLOCKED_FINISH_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST",
                           "SPII", "IMAGE_SAFETY", "RECITATION"}


# A per-minute quota (429 RESOURCE_EXHAUSTED) does not clear in 5-10 s: the
# window is a minute. Several jobs calling at once hit it (19-nov-2026: five
# 90-min chunks in parallel lost two runs to it after their transcription).
RATE_LIMIT_MARKERS = ("429", "RESOURCE_EXHAUSTED")
_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")


def is_rate_limited(message) -> bool:
    return any(m in str(message) for m in RATE_LIMIT_MARKERS)


def retry_wait(message, attempt) -> float:
    """Seconds to wait before retry number ``attempt`` (0-based) of a model
    call that failed with ``message``: Google's own ``retryDelay`` when it
    names one, else 20/40/60 s for a rate limit and 5/10/20/40 s for anything
    else transient (overload, empty body)."""
    text = str(message)
    if is_rate_limited(text):
        m = _RETRY_DELAY.search(text)
        if m:
            return min(90.0, float(m.group(1)) + 2.0)
        return min(60.0, 20.0 * (attempt + 1))
    return min(40.0, 5.0 * (2 ** attempt))


def raise_if_blocked(response):
    """Raise GeminiBlockedError when the API refused to answer on policy grounds."""
    pf = getattr(response, "prompt_feedback", None)
    reason = getattr(pf, "block_reason", None)
    if reason:
        name = getattr(reason, "name", None) or str(reason)
        raise GeminiBlockedError(
            f"Gemini blocked this video's content ({name}). The AI provider's "
            "usage policies reject this material, so it can't be analyzed.")
    for c in (getattr(response, "candidates", None) or []):
        fr = getattr(c, "finish_reason", None)
        name = (getattr(fr, "name", None) or str(fr or "")).upper()
        if name in _BLOCKED_FINISH_REASONS:
            raise GeminiBlockedError(
                f"Gemini blocked its answer for this video ({name}). The AI "
                "provider's usage policies reject this material, so it can't be analyzed.")


def _get_response_text(response) -> str:
    try:
        text = response.text
        if text:
            return text
    except Exception:
        pass

    parts = []
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                parts.append(part_text)
    return "\n".join(parts).strip()


def _calculate_cost_analysis(response, model_name: str) -> Optional[dict]:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return None
    prices = lookup_model_prices(model_name)
    price_estimated = prices is None
    if prices is None:
        # Unknown model: conservative estimate so the UI shows something sane.
        prices = (0.50, 3.00)
    input_price_per_million, output_price_per_million = prices
    prompt_tokens = usage.prompt_token_count or 0
    output_tokens = usage.candidates_token_count or 0
    # Thinking tokens bill at the output rate even though they are invisible.
    thinking_tokens = getattr(usage, "thoughts_token_count", 0) or 0
    input_cost = (prompt_tokens / 1_000_000) * input_price_per_million
    output_cost = ((output_tokens + thinking_tokens) / 1_000_000) * output_price_per_million
    total_cost = input_cost + output_cost
    return {
        "input_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
        "model": model_name,
        "price_estimated": price_estimated,
    }


def _thinking_config_from_env(model_name: str):
    """GEMINI_THINKING_SCORE: off (default) | low | high | <token budget>.

    Applied only to the scoring stage. Gemini 3 models take thinking_level,
    Gemini 2.5 takes thinking_budget; returns None (= model default) if the
    setting is off or the SDK rejects the config."""
    raw = (os.getenv("GEMINI_THINKING_SCORE") or "off").strip().lower()
    if raw in ("", "off", "0", "none", "false"):
        return None
    try:
        if raw.isdigit():
            return genai_types.ThinkingConfig(thinking_budget=int(raw))
        if raw in ("low", "high"):
            if model_name.startswith("gemini-3"):
                return genai_types.ThinkingConfig(thinking_level=raw)
            return genai_types.ThinkingConfig(thinking_budget=2048 if raw == "low" else 8192)
    except Exception as e:
        _log(f"⚠️ Ignoring GEMINI_THINKING_SCORE={raw!r}: {e}")
    return None


def _config_for_strategy(strategy: str, mode: str, model_name: str) -> genai_types.GenerateContentConfig:
    # The detail stage writes creative copy (hooks/descriptions) — it gets a
    # high temperature; timestamps are validated and word-snapped afterwards.
    # The score stage stays precise. Fallback strategies get conservative.
    creative = mode == "detail"
    kwargs = {
        "response_mime_type": "application/json",
        "candidate_count": 1,
    }
    if strategy == "strict-json":
        kwargs["temperature"] = 0.7 if creative else 0.1
    elif strategy == "json-text-recovery":
        kwargs["temperature"] = 0.2 if creative else 0.0
    else:  # structured-schema: schema-enforced output, primary strategy
        kwargs["temperature"] = 0.9 if creative else 0.2
        kwargs["response_schema"] = DetailResponse if mode == "detail" else ScoreResponse
        if mode == "score":
            thinking = _thinking_config_from_env(model_name)
            if thinking is not None:
                kwargs["thinking_config"] = thinking
    return genai_types.GenerateContentConfig(**kwargs)


def main() -> int:
    _configure_stdio()

    parser = argparse.ArgumentParser(description="Run a single Gemini request for clip scoring/detailing.")
    parser.add_argument("--mode", choices=["score", "detail"], required=True)
    parser.add_argument("--input", dest="input_path", required=True)
    parser.add_argument("--output", dest="output_path", required=True)
    parser.add_argument("--strategy", default="structured-schema")
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY.")

    with open(args.input_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    model_name = args.model
    client = genai.Client(api_key=api_key)
    config = _config_for_strategy(args.strategy, args.mode, model_name)
    language = str(payload.get("language") or "unknown")

    template = SCORE_PROMPT_TEMPLATE if args.mode == "score" else DETAIL_PROMPT_TEMPLATE
    fmt = {
        "video_duration": payload["video_duration"],
        "language": language,
        "windows_json": json.dumps(payload["windows"], ensure_ascii=False),
    }
    if args.mode != "score":
        # Score mode receives every window, not a shortlist, so a count target
        # derived from it would be meaningless — and the score template has no
        # placeholder for one: it ranks whatever it is given.
        fmt["min_clips"], fmt["max_clips"] = clip_count_targets(len(payload.get("windows") or []))
        fmt["min_secs"], fmt["max_secs"] = clip_duration_bounds()
    prompt = template.format(**fmt)

    _log(f"🤖 Gemini worker request: mode={args.mode} strategy={args.strategy} model={model_name} items={len(payload.get('windows', []))}")
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )

    raw_text = _get_response_text(response)
    # With response_schema the SDK returns an already-validated object; fall
    # back to the text-repair path only when that is unavailable.
    parsed_obj = getattr(response, "parsed", None)
    if parsed_obj is not None:
        parsed = parsed_obj.model_dump() if hasattr(parsed_obj, "model_dump") else parsed_obj
    else:
        parsed = _parse_json_response_text(raw_text)
    result = {
        "mode": args.mode,
        "payload": parsed,
        "cost_analysis": _calculate_cost_analysis(response, model_name),
        "raw_text": raw_text,
    }
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    _log(f"✅ Gemini worker success: mode={args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
