# Headless Shorts runner: rating, top-N render, checks, approval package

`shorts_pipeline.py` takes a URL (or a local file) to YouTube Shorts that wait
for a person's approval. Nothing is ever uploaded.

```bash
python shorts_pipeline.py <url> --minutes 90 --top 3 [--out output/<slug>]
python shorts_pipeline.py <url> --input <local.mp4> ...   # skip the download
python shorts_pipeline.py --stage report --out output/<slug>   # re-run one stage
```

Stages, each re-runnable on an existing out dir:

- **run**: `main.py` as a subprocess with `AUTO_LAYOUT=1`, `AUTO_HOOK=1`,
  `AUTO_CAPTIONS=1`, `RATE_CLIPS=1`, `RENDER_TOP_N=<top>`,
  `MAX_SOURCE_MINUTES=<minutes>`, and `CLIP_WORKERS` (the env value, else 1 with
  a GPU and 3 without), plus a wider pool for the top N: `SHORTLIST_MAX` (4 x
  top, at least 10; `clip_selection.shortlist_target` stops at 10 without it),
  `CLIP_TARGET_MIN`/`MAX` (2-3 x top) and `VIEWER_CANDIDATES` (2 x top: on a
  Twitch VOD, the most-clipped windows no clip covers get a detail call of their
  own, `twitch_signals.uncovered_hot_windows`); an env value wins. Every output
  line goes to `pipeline.log` with elapsed
  seconds; stage boundaries and `CLIP_READY` lines go to `stages.json`.
  With `--input` the URL travels as `SOURCE_URL`, so a local copy of a Twitch
  VOD still gets its viewer clips (pass `--stream` for the streamer template).
- **smoking screen** (`content_screen.py`, `SCREEN_SMOKING=1`, `--screen
  smoking`, the default; `none` turns it off): after rating, main.py walks the
  ranked candidates and screens each until it has the top N clean ones. Two
  Gemini calls per candidate at temperature 0, each with a frame every 2 s (at
  most 30) at 1280 px and the second set offset by 1 s, so a small webcam box
  still shows a hand at the mouth and a quick puff between frames is not
  missed; either call flagging flags the clip. Two closed questions ("when
  unsure, true"): is someone seen smoking or vaping (`seen`), and is the talk,
  title or hook about smoking or drugs (`talk`). A flagged candidate is never
  rendered, even when that leaves fewer than N; its `screen` (`flagged`,
  `seen`, `talk`, `at` seconds, `what`) stays in `metadata["candidates"]`. A
  screen that fails keeps the candidate, marked `flagged: None` (unchecked).
  With `SCREEN_GAMEPLAY_ONLY=1` (the runner sets it with the screen) a
  candidate only `seen` (the talk clean) is kept as `gameplay_only`: the edit
  stage renders it with the webcam cropped out
  (`facecam_template.frame_gameplay`: a 4:5 game window away from the webcam
  over a blurred fill) and screens the finished edit again
  (`content_screen.check_video`). A failed render, a failed edit, a failed
  check or a second flag drops it (`edits.json` `excluded`, listed under
  `dropped`): `rendered_shorts` skips it and main.py's render, which shows the
  webcam, is never the fallback.
- **brand-safe copy** (`content_screen.clean_all`, `SCREEN_COPY=1`, set with
  the screen): the hook, title and three descriptions of every short that will
  render are rewritten brand-safe by one Gemini call each at temperature 0 (no
  profanity, sexual, smoking or drug references; a safe field comes back word
  for word), before main.py renders, so the burned hook is the clean one. The
  answer is checked in code: any word `CRUDE` still finds is masked to its
  first letter (`f***`), and a failed call masks only. The old values stay in
  `copy_screen.was`. Burned captions keep the speech as said. The same call
  holds the channel rules (a 3-5 word hook, a title under 45 characters with
  no part numbers, 2 topical hashtags plus #Shorts), and
  `content_screen.house_copy` holds them in code after it: a long hook keeps
  its first clause that fits (else stays as is), the title is cut at a
  separator or a word, the tags are cut to 2 + #Shorts in the list and the
  description.
- **edit** (`shorts_variants.full_edit`, `--edit full`, the default; `--edit
  none` keeps main.py's render): each short is re-made from its clip before
  captions and hook (`subtitled_<g>_hooked_<g>_<clip>.mp4` -> `<clip>.mp4`), with
  the job transcript's words for that clip. Stretches with no word AND quiet
  audio (below half the clip's median loudness) longer than 0.45 s are cut to
  0.15 s each side; loud wordless action (a crash, a scream) is never cut.
  Gameplay filler is rarely quiet, so on-screen motion counts too
  (`motion_profile`, a 36x64 grey frame every 0.1 s): a wordless window whose
  loudness and motion (each over the clip's median, averaged) is under
  `DULL_INTEREST` (0.75), averaged over 1 s, is dull, and a dull run over
  1.2 s is cut to 0.2 s each side, the opening and the tail whole (the Short
  starts on movement). It ends on the peak: after the last moment at 1.3x the
  median or more in the back 60% (and after the last word), a tail longer than
  1.5 s whose mean is under 0.8 goes whole from 0.5 s after that moment
  (`ends_on_peak`). These cuts never take more than 35% of the clip, the tail
  first, then the longest runs. An outro phrase in the back 60%
  (`clip_selection.outro_start`) is cut to the end. `edits.json` `trim` says
  how much went (`quiet`, `dull` seconds, `outro_at`). Then
  a 1.6 s cold open (the loudest window in the back 60%, skipped when it would
  pass 59.5 s), punch-ins on the audio beats (one per 3.5 s at most), one-word
  captions (`CAPTION_PRESETS["oneword"]` at `shorts_variants.CAPTION_SIZE`, 36, not
  the preset's 70, so a word stays ~6% of the frame tall and the gameplay
  shows; `--caption-size` overrides) ~30% up the frame
  (`CAPTION_MARGIN_V`, clear of the bottom 20% the Shorts title and buttons
  cover), the hook, synthetic sound effects
  (ffmpeg noise/sine, no third-party audio) and -14 LUFS. Output
  `edited_clip_<n>.mp4` + `.ass` + `.words.json`, listed in `edits.json` against
  the render it replaces; `rendered_shorts` uses an edit only while that render
  is still the one on record. A failed edit keeps the render and marks the
  stage. The zoom is a per-frame `scale` then a fixed `crop`: a crop whose size
  changes per frame (punch_in's sendcmd) segfaults the image's ffmpeg on CPU.
  `python shorts_variants.py --clip ... --hook ... --out ...` renders the plain
  (B) and full (C) edit of one clip side by side.
  **Streamer template** (`facecam_template.py`, `--template facecam`, the
  default; `none` keeps main.py's framing), **only for a YouTube or Twitch live
  stream or its recording** (`is_youtube_stream`: a YouTube or Twitch URL in
  `run.json`, and either `run.json["stream"]`, which `stream_batch` sets with
  `--stream` on every chunk, or `metadata["source_live_status"]` in is_live /
  was_live / post_live, which main.py records from its download's extraction;
  a Twitch past broadcast is was_live, a highlight or upload is not). Any other
  source, a non-stream video or another site's stream, keeps main.py's
  framing even with a webcam in it. For a stream, before the edit, each short's span
  is cut again from the horizontal source (`metadata["source_video"]`), and
  when a webcam is found the clip is re-framed as the
  stream-clip look: the webcam enlarged in the top 38% (`CAM_RATIO`), the
  gameplay below at full height, centred on the side away from the webcam.
  The webcam is found by `clip_box`: every person YOLO finds in the four
  corner regions over 12 samples of the clip, the ones who stay put (game
  characters move) make the webcam, its box is their outline pinned to the
  corner it sits in (people spread over the middle of the frame are a
  full-screen camera: no template), snapped to the camera's own border
  (`snap_box`: the time-averaged gradient peaks on the one edge that stays put;
  no clear peak keeps the estimate). Faces are not used: a stream webcam face
  is ~40 px and BlazeFace shrinks its input to 128 px; camera_inset's
  biggest-person `detect` is only the fallback, as it picks the game character.
  It runs per clip because an overlay can change size between parts of a
  stream. Only the people next to the one seen most, and seen nearly as often
  (`webcam_group`), make the box: a game character standing still in a
  cutscene is anchored too, but apart and rarer. The snap looks only 15% of
  the box's size either side of each edge (`SNAP_REACH`), as the people
  outline is already close and a stream caption under the camera is a strong
  edge that stays put too. The band is the largest window inside the box.
  The stream's own overlays are kept out of the gameplay band
  (`overlay_boxes` / `find_overlays`, 24 samples at 960 px): a fixed caption
  is the median frame's edges that stay unchanged in 85% of samples while the
  game under it moves; the chat is a group of blocks that hold text in 90% of
  samples while changing, touching a frame edge. The gameplay window slides to
  the position covering least of them (with a 1.2% margin), zooming in up to
  15% when that clears them all; what it still covers is blurred
  (`blur_chain`: crop/gblur/overlay). A failed search avoids nothing. Punch-ins then zoom only the gameplay band
  (`zoom_from`). No webcam, an already vertical source or any failure: the
  clip keeps main.py's framing; `edits.json` records `layout` per short.
- **English letters only** (`latin_text.py`, `--script latin`, the default;
  `any` keeps the speech's script): the speech can be Hindi, but what the
  viewer reads is in Latin letters. The edit stage romanises the caption words
  one for one (timings kept) and the hook, as Hinglish ("bahut ganda maar
  diya"); the package stage rewrites a title, description or hashtag that is
  not Latin in English. Gemini does both when a key is there; every answer is
  checked in code (same word count, Latin letters only) and anything failing
  falls back to a fixed Devanagari table, so the output is always Latin. Copy
  and words already in Latin letters never call Gemini. The dashboard path is
  unchanged.
- **verify** (`verify_shorts.py`): per rendered short (the edit when there is
  one, checked against its own captions and words), 9:16, 5-60 s, video and
  audio streams, a clean full decode, loudness (informational, -14 LUFS ±3),
  and the caption sidecar (parses, monotonic, in bounds, aligned to the clip's
  transcript words) -> `verification.json`. The alignment check compares the
  sidecar with the transcript it was made from; it cannot see a cut whose audio
  is offset. ffmpeg/ffprobe missing = that check is `ok: None`, not a crash.
- **report** (`shorts_report.py`): `report.md` / `report.json` with every
  candidate ranked (timestamps, the five scores, summary), the rendered shorts
  with their copy and checks, the Gemini cost and the stage timings.
- **package**: `publish/short_<rank>/` with a copy of the video, `title.txt`,
  `description.txt`, `hashtags.txt`, `metadata.json`, and
  `publish/approval.json` with every short `pending_approval`. A status a
  reviewer sets is kept across re-runs only for the same video bytes (sha256);
  a re-render goes back to pending. Copies, never hard links: ffmpeg `-y`
  rewrites a render in place and would change a reviewed file.

## Clip quality (channel rules the runner sets)

`child_env` sets these for main.py (an env value wins):

- `CLIP_MIN_SECONDS=20`, `CLIP_MAX_SECONDS=35`: the clip band (the edit can
  trim a clip under it).
- `CLEAN_BOUNDARIES=1`: after clip picking (transcript or vision), each
  clip is held to the band keeping its end, the payoff
  (`clip_selection.fit_band`: a short vision pick gains setup before it), then
  `clip_selection.clean_bounds` moves a start that lands mid-sentence or on a
  continuation ("but", "and", "so"...) to the nearest sentence start within
  4 s, the earlier one on a tie, unless that breaks the band; and ends the clip
  before an outro phrase (subscribe, next video, thanks for watching...). A
  clip the outro leaves under 8 s is dropped. The old bounds stay in
  `bounds_before_clean`.
- `MIN_RENDER_SCORE=50`: after rating and ranking, a rated candidate under 50
  is not rendered (`clip_rating.apply_floor`, `below_floor`), even when that
  leaves fewer than `--top`; the best candidate always stays. A candidate the
  rating could not score (the model was down) fails too: the detail pass's
  own `predicted_score` is not a check. The report shows `no (under quality
  floor)`, `no (not rated)` or `no (screened out)` against each skipped one.
- `MIN_SPEECH_WORDS_PER_MIN=40` with `VISION_KEEP_TRANSCRIPT=1`:
  commentary-light gameplay (a fails compilation runs ~20 words a minute) is
  clipped by Gemini watching it, with the story rules in
  `VISUAL_PROMPT_TEMPLATE` (one micro-story, open on movement, end on the
  payoff, no outro), and its words are kept for captions and clean
  boundaries. The public default (5 words a minute, transcript dropped) is
  unchanged outside the runner.
- `STREAMER_REACTION=1`, `CUTSCENE_GATE=1`, `STREAM_VISION=1` and
  `STREAM_ACTION_STRETCHES=15`: see below.

## Streamer reaction and cutscenes

A stream's transcript holds every voice. In a story game the scripted cutscene
dialogue reads best as text, so the text-only passes shortlisted cutscenes the
streamer sat through in silence (a "THE ENDING" stream came back as five
cutscenes, rated 50-72). Two signals fix that:

- **Streamer reaction** (`streamer_signals.py`, `STREAMER_REACTION=1`). The
  webcam is found once per 10-minute block (`find_streamer`: the biggest
  person who stays put in a corner across 8 frames, so a cut-out webcam with
  no border and a moving overlay both work, and a still overlay icon does
  not), then the face (MediaPipe, else the upper middle of that person).
  Stretches are decoded as a 64 px grey face crop at 5 fps (B-frames and loop
  filter skipped; 4 parallel decodes run ~12-24x realtime). Per frame pair the
  crop is aligned (phase correlation) and the mouth band's change minus the
  eyes band's is the activity, so a head that turns scores ~0 and a mouth
  that talks does not. Calibrated on the stream's own 20th-80th percentiles,
  a window gets `active_share` (seconds animated), `word_share` (transcript
  words said while animated: the rest are the game's) and `reaction`, their
  mean. In `get_viral_clips` the best `2 x shortlist` windows by text
  (`STREAMER_POOL_FACTOR`) are measured and reranked by `score x (0.5 +
  reaction)` before the shortlist is cut (`rerank_windows`). After rating,
  each candidate gets `streamer`, and one under `STREAMER_REACTION_MIN` (0.2)
  is capped at 40 (`gate`, `gates: ["streamer_silent"]`). The early pick
  during the download is skipped (it has no video yet). No webcam found:
  nothing changes.
- **Cutscene gate** (`clip_rating`, `CUTSCENE_GATE=1`). The rating call gets
  6 frames and also returns `frame_kinds`, a closed choice per frame
  (gameplay, cutscene, menu, other; the webcam overlay ignored). A clip whose
  game frames are at least half cutscene is capped at 40 (`gates:
  ["cutscene"]`, `footage`, the uncapped score in `overall_before_gates`).

Both caps sit under the runner's floor of 50, so a gated clip is not rendered,
not even as the "keep the best one" fallback (`apply_floor`): a run where
every candidate is gated renders nothing. The report shows `no (cutscene)` or
`no (streamer silent)`.

- **Stream vision** (`STREAM_VISION=1`, on a livestream recording: `--stream`
  sets `SOURCE_IS_STREAM=1`, else the download's live status). With the gates
  on, the text detail pass still chose the dialogue inside each window. So on
  a stream, after the shortlist is cut, `get_viral_clips` hands the
  shortlisted windows, widened 30 s each side and merged
  (`clip_selection.stretches_around`), to `get_visual_clips` (still the only
  stage that sends Gemini video): each stretch is watched as its own 360p /
  1 fps proxy, 4 at once, with `STREAM_VISUAL_PROMPT_TEMPLATE` (live gameplay
  action and the streamer's reaction to it, never cutscenes or menus, hook
  naming what happens on screen) and up to 2 clips per stretch. The
  streamer's own lines (`streamer_signals.speaker_lines`: words said while
  the webcam mouth moves) go with each stretch as `STREAMER_LINES`. Clips
  carry `picked_by: "stream_vision"`. Nothing usable back: the text detail
  pass runs as before. The rating and both caps then apply as above.
- **Action scan** (`action_scan.py`, `STREAM_ACTION_STRETCHES=15`). The
  transcript's shortlist never points at a chase or a shootout nobody talked
  over, so the whole VOD is scanned too, with no video decode: bytes of the
  non-key video packets per second (ffprobe reads the container; an encoder
  spends bits on change) and the audio's RMS level per second (8 kHz mono),
  each scaled to the stream's median and IQR, averaged and smoothed over
  20 s. Transient onsets were tried and dropped: they fire on dialogue as
  much as on gunfire. The two reads run in parallel from the start of
  `get_viral_clips` (~2.5 min for 6 h). The best 15 peaks at least 150 s
  apart that no shortlisted stretch covers become 120 s stretches the vision
  pass also watches; each stream-vision clip records `action_pct`, where its
  action ranks in the stream. On a 6 h GTA stream the scan put a helicopter
  attack at the 96th percentile and a car crash at the 88th, cutscenes at
  the 6th-8th and an escort walk at the 20th. The scan runs as a child
  process (`action_scan.start`, the module run as a script): in a thread of
  main.py its packet parsing held the interpreter lock and stretched the
  window scoring beside it from ~2 to ~12 minutes.
- **Gameplay-first frame** (edit stage, `shorts_pipeline.gameplay_first`). A
  clip the action carries and the streamer does not (`streamer.reaction` <
  0.4 and `action_pct` >= 75) is framed with `facecam_template.frame_gameplay`
  (the webcam cropped out, a 4:5 game window over a blurred fill) instead of
  the streamer template, which would blow up a still face and squeeze the
  explosion into a strip. `edits.json` records `layout: "gameplay"` and
  `gameplay_first: true`; a failed gameplay render falls back to the
  template. Clips without both signals keep the template. A rerun can
reuse an earlier run's words: `--transcript transcript.json` (the
`transcript` of its metadata) skips transcription.

## Re-rendering chosen candidates (`--from`, `--pick`, `--frame whole`)

Picking is stochastic (a vision pass, a rater), so "render #9 instead of #3"
cannot be had by running again. `--from DIR --pick 1,9,3@98-136` copies DIR's
candidates into the new job (`candidates_in.json`; main.py reads only that
copy) and renders exactly those, in that order (`candidate_pick.py`,
`CANDIDATES_FROM` + `RENDER_PICK`). `N@START-END` sets a candidate's span in
source seconds, held inside the video; the old span stays as
`span_before_pick`. The analysis, the clean-boundary pass, the rating, the
streamer gates and the quality floor are skipped (the person chose); the
smoking screen and brand-safe copy still run. A pick naming a number the
earlier run does not have fails the run: it never falls back to a fresh pick.

`--frame whole` (`FRAMING=whole`) renders every scene GENERAL at the
source's full width (`GENERAL_CONTENT_HEIGHT_RATIO=0.32`): no crop that
follows a person and none that overflows the sides. For edited sources whose
own on-screen text sits near the edges, which TRACK and the default 0.42
GENERAL both cut. The game picture is smaller in exchange.

A silent edited source (music and its own captions) watched in one pass gave
4 clips in 11.6 min; `VISION_SEGMENT_SECONDS=120` makes each 2-min stretch
give its own picks (11 in the same video).

## Posting (`shorts_publish.py`, never part of `all`)

```bash
python shorts_pipeline.py --stage approve --ranks 1,2,3 --out output/<slug>
python shorts_pipeline.py --stage publish --out output/<slug> [--privacy public|unlisted|private]
       [--start 2026-11-20T18:00 --every-hours 24 --timezone Asia/Kolkata] [--profile NAME] [--dry-run]
python shorts_pipeline.py --stage post-status --out output/<slug>
```

- `approve` records the decision and the sha256 of the video reviewed.
  `publish` posts only `approved` entries whose packaged video still has those
  bytes; a changed video goes back to `pending_approval`.
- YouTube only, through Upload-Post with the same fields as the dashboard
  (`social_platforms.upload_fields`). Key from `UPLOAD_POST_API_KEY` only (env /
  `.env`, never an argument, never printed); profile from `--profile` or the
  one profile with YouTube connected.
- Each result is written to `approval.json` right after its upload (`posted` +
  request id, or `publish_failed` + reason), so no short is posted twice; the
  package stage carries that record across re-runs. `post-status` records
  Upload-Post's final status and the YouTube link when it gives one.
- `--hashtags '#A,#B'` puts those first (YouTube shows the first three above
  the title), then the clip's own (at most 5 topical), `#Shorts` last.
- Every post credits its source above the tags: `🎥 Credit: <name> · full
  stream: <link to the moment>` (`credit_line`). The name is `--credit NAME`,
  else the channel `stream_fetch` recorded; the link is rebuilt from the
  package's `metadata.json` `source` (YouTube, Twitch or Kick over https only,
  with the stream offset), never pasted from it. `--no-credit` leaves it out;
  `approval.json` keeps the line sent (`credit_sent`).

## Rating (`clip_rating.py`, `RATE_CLIPS=1`)

After the detail pass, every candidate gets one Gemini call with three frames
(six with `CUTSCENE_GATE=1`, <= 768 px) from inside the clip and the clip's own words with relative times,
never the video. Rubric, 0-10 each: `hook_strength` (first 2 s),
`energy_pacing`, `narrative_completeness` (stands alone, setup and payoff),
`av_clarity`, `retention_potential`, each with a <= 20-word rationale and a
summary. `overall` (0-100) is computed in code from fixed weights (hook and
retention 0.30, energy and story 0.15, clarity 0.10); the model's numbers are
clamped and its text truncated. A transient error is retried (`RETRY_WAITS`), a
policy block or any other failure leaves that candidate's `rating` None and it
ranks by `predicted_score`.

On a Twitch VOD with viewer clips each candidate also gets `viewer_views`
(`twitch_signals.views_in`: the views of the viewer clips lying at least half
inside it), and the ranking adds up to `VIEWER_RANK_WEIGHT` points (40) on a
log scale, the most-viewed candidate getting all of them
(`clip_rating.rank_value`, recorded as `rank_score`). The rubric judges a
clip on its own and rated the moments viewers clipped most among the lowest.
`VIEWER_RANK_WEIGHT=0` ranks by the rating alone.

The rating, smoking-screen and copy clients come from
`clip_rating.make_client`: each call times out after 90 s
(`CALL_TIMEOUT_MS`) and the timeout is retried as transient. Without it one
hung copy call held a run for 12+ minutes with nothing logged.

`RENDER_TOP_N=n` keeps every candidate under `metadata["candidates"]` (with
`candidate_index`, 1-based, and `rank`) and renders only the n best:
`metadata["shorts"]` is that ranked list, so `CLIP_READY i`, `_clip_{i+1}` and
`shorts[i]` agree as before. Neither flag is a remote-worker job option, and
`remote_worker.clean_metadata` drops a `candidates` list a worker sends. The
dashboard path sets neither.

## YouTube copy (`gemini_worker.normalize_youtube_copy`)

The detail and vision prompts also ask for `video_description_for_youtube_short`
and `youtube_hashtags` (both optional in the schema). Every clip goes through
`normalize_youtube_copy` in code: title <= 100 chars, no `<` / `>`, description
falling back to the title, at most 5 topical tags plus `#Shorts` (always last,
always in the description), within YouTube's 5000-byte limit. Run again after
hook grounding rewrites a title.

## A stream that is still live

With a cap on the minutes, `main._live_head` fetches the broadcast's first N
minutes from its start (yt-dlp `live_from_start`) instead of recording the live
edge; see `proxy-routing.md`.
