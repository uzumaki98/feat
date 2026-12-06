"""Streamer template: the webcam on top, the gameplay below.

The look of most stream-clip channels: the streamer's camera, enlarged, fills
the top band; the game fills the rest; the hook sits on the seam. It needs the
horizontal source, because the vertical render has already thrown the webcam
box away, so the Shorts runner's edit stage cuts the clip from the source
again, finds the webcam (camera_inset.detect) and stacks the two here. A clip
without a usable webcam (a menu, a full-screen IRL camera) keeps main.py's
framing.

Only crop, scale, unsharp (the enlarged camera), gblur/eq/overlay (a small
webcam's window over its blurred fill) and vstack: a plain ffmpeg graph run
by ``render``.
"""
import subprocess

# Share of the height the camera band takes. Stream-clip channels sit around
# 35-40%: the face reads, and the game keeps the larger half.
CAM_RATIO = 0.38
# A webcam enlarged more than this goes soft: it is shown as a smaller window
# (at most this enlargement) and the gameplay gets the height, down to a band
# of CAM_MIN_RATIO.
CAM_MAX_UPSCALE = 2.6
CAM_MIN_RATIO = 0.26


def _even(v):
    v = int(round(v))
    return max(2, v - v % 2)


def cam_crop(box, orig_w, orig_h, aspect):
    """The largest ``aspect`` window INSIDE the webcam box (2% in from its
    border), so the band is scaled uniformly, the face is never stretched and
    nothing around the camera (counters, menus) leaks into the band."""
    x, y, w, h = box
    x, y, w, h = x + 0.02 * w, y + 0.02 * h, 0.96 * w, 0.96 * h
    if w / float(h) > aspect:
        want = h * aspect
        x, w = x + w / 2.0 - want / 2.0, want
    else:
        want = w / aspect
        y, h = y + h / 2.0 - want / 2.0, want
    w, h = _even(min(w, orig_w)), _even(min(h, orig_h))
    x = _even(max(0, min(x, orig_w - w))) if x > 1 else 0
    y = _even(max(0, min(y, orig_h - h))) if y > 1 else 0
    return w, h, min(x, orig_w - w), min(y, orig_h - h)


def _overlap_area(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))


AVOID_PAD = 0.012               # share of the width kept clear around an overlay
AVOID_ZOOMS = (1.0, 1.05, 1.1, 1.15)   # how far the window may zoom in to clear them


def game_crop(box, orig_w, orig_h, aspect, avoid=()):
    """Gameplay window of ``aspect``, full height, centred on the part of the
    frame the webcam does not cover, and kept off the webcam when it fits.

    ``avoid``: the stream's own overlays (``find_overlays``: a fixed caption,
    the chat), each with ``AVOID_PAD`` of margin. The window slides to the
    position covering the least of them, the nearest such position to the
    centre, zooming in a little (``AVOID_ZOOMS``) when that clears them all;
    what it still covers is blurred by the caller (``blur_chain``)."""
    if not avoid:
        return _game_window(box, orig_w, orig_h, aspect, (), orig_h)[:4]
    pad = int(orig_w * AVOID_PAD)
    padded = tuple((x - pad, y - pad, w + 2 * pad, h + 2 * pad) for x, y, w, h in avoid)
    first = None
    for z in AVOID_ZOOMS:
        got = _game_window(box, orig_w, orig_h, aspect, padded, _even(orig_h / z))
        first = first or got
        if got[4] == 0:
            return got[:4]
    return first[:4]


def _game_window(box, orig_w, orig_h, aspect, avoid, h):
    """``(w, h, x, y, overlay area covered)`` for a window ``h`` tall."""
    w = _even(h * aspect)
    if w > orig_w:
        w = orig_w
        h = _even(w / aspect)
    y = (orig_h - h) // 2 // 2 * 2
    if box:
        bx, _, bw, _ = box
        if bx + bw / 2.0 < orig_w / 2.0:      # webcam on the left
            lo, hi = bx + bw, orig_w
        else:                                  # webcam on the right
            lo, hi = 0, bx
    else:
        lo, hi = 0, orig_w
    fits = hi - lo >= w
    centre = (lo + hi) / 2.0 if fits else orig_w / 2.0
    x = int(round(centre - w / 2.0))
    if fits:
        x = max(int(lo), min(x, int(hi) - w))
    x = max(0, min(x, orig_w - w))
    x -= x % 2

    def cost(cx):
        return sum(_overlap_area((cx, y, w, h), a) for a in avoid)
    if avoid:
        lo_x, hi_x = (int(lo), int(hi) - w) if fits else (0, orig_w - w)
        x = min(range(lo_x + lo_x % 2, hi_x + 1, 2),
                key=lambda cx: (cost(cx), abs(cx - x)), default=x)
    return w, h, x, y, cost(x)


# --- the stream's own overlays ------------------------------------------------
# A stream lays its own graphics over the game: a fixed caption ("EVERY DEATH =
# ...", a goal counter) and the chat. Cropped into the gameplay band they turn
# into cut-off giant letters. Both are found from the clip's pixels: a caption
# is edges that never move while the game under it does; the chat is a block of
# text that changes all the time (never still, always busy) against a frame
# edge. Game characters and scenery move, so neither shows up.
OVERLAY_SAMPLES = 24
OVERLAY_W = 960                # analysis width
OVERLAY_BLOCK = 24             # px at analysis width
STATIC_TOL = 10                # grey levels from the clip's median that count as unchanged
STATIC_SHARE = 0.85            # share of samples a caption pixel stays unchanged
BUSY_DENSITY = 0.06            # edge share of a block holding text
BUSY_SHARE = 0.9               # share of samples a chat block holds text
BUSY_MIN_BLOCKS = 4


def _components(mask):
    import cv2
    import numpy as np
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in stats[i][:4]) + (int(stats[i][4]),) for i in range(1, n)]


def find_overlays(frames, cam=None):
    """Overlay boxes ``[(x, y, w, h)]`` in the frames' own pixels.

    ``frames``: grey frames (2-D uint8 arrays, one size) sampled across the
    clip; ``cam``: the webcam box in the same pixels, never reported (it is
    the band). A fixed caption: edges of the median frame whose pixels stay
    within ``STATIC_TOL`` in ``STATIC_SHARE`` of samples, letters merged into
    lines. The chat: blocks holding text (``BUSY_DENSITY``) in ``BUSY_SHARE``
    of samples while changing, a group of ``BUSY_MIN_BLOCKS`` touching a frame
    edge (stray busy blocks in the game stand alone)."""
    import cv2
    import numpy as np
    if len(frames) < 4:
        return []
    st = np.stack(frames).astype(np.float32)
    fh, fw = st.shape[1:]
    med = np.median(st, 0)
    static = (np.abs(st - med) < STATIC_TOL).mean(0)
    keep = np.ones((fh, fw), bool)
    if cam:
        cx, cy, cw, ch = (int(v) for v in cam)
        pad = int(0.02 * fw)
        keep[max(0, cy - pad):cy + ch + pad, max(0, cx - pad):cx + cw + pad] = False
    out = []
    # Fixed captions.
    text = (cv2.Canny(med.astype(np.uint8), 80, 160) > 0) & (static > STATIC_SHARE) & keep
    merged = cv2.dilate(text.astype(np.uint8), np.ones((9, 25), np.uint8))
    for x, y, w, h, _ in _components(merged):
        if text[y:y + h, x:x + w].sum() < 60 or w * h > 0.25 * fw * fh:
            continue          # a speck, or a still scene rather than a caption
        out.append((x, y, w, h))
    # The chat.
    B = OVERLAY_BLOCK
    hb, wb = fh // B, fw // B
    if hb and wb:
        edges = np.stack([cv2.Canny(f, 80, 160) > 0 for f in frames]).astype(np.float32)
        dens = edges[:, :hb * B, :wb * B].reshape(len(frames), hb, B, wb, B).mean((2, 4))
        still = static[:hb * B, :wb * B].reshape(hb, B, wb, B).mean((1, 3))
        kb = keep[:hb * B, :wb * B].reshape(hb, B, wb, B).mean((1, 3)) > 0.5
        busy = ((dens > BUSY_DENSITY).mean(0) >= BUSY_SHARE) & (still < 0.6) & kb
        grown = cv2.dilate(busy.astype(np.uint8), np.ones((3, 3), np.uint8))
        for x, y, w, h, _ in _components(grown):
            if busy[y:y + h, x:x + w].sum() < BUSY_MIN_BLOCKS:
                continue
            if not (x <= 1 or y <= 1 or x + w >= wb - 1 or y + h >= hb - 1):
                continue
            out.append((x * B, y * B, w * B, h * B))
    return out


def overlay_boxes(clip_path, cam=None, samples=OVERLAY_SAMPLES):
    """``find_overlays`` on a horizontal clip, boxes in its own pixels."""
    import cv2
    import shorts_variants
    fw, fh, _, duration = shorts_variants.probe(clip_path)
    if not duration or not fw:
        return []
    s = OVERLAY_W / float(fw)
    size = (OVERLAY_W, max(OVERLAY_BLOCK, int(round(fh * s))))
    times = [duration * (i + 0.5) / samples for i in range(samples)]
    frames = [cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
              for f in _probe_frames(clip_path, times)]
    cam_s = tuple(v * s for v in cam) if cam else None
    out = []
    for x, y, w, h in find_overlays(frames, cam_s):
        x0, y0 = max(0, int(x / s)), max(0, int(y / s))
        out.append((x0, y0, min(fw - x0, int(round(w / s))), min(fh - y0, int(round(h / s)))))
    return out


def blur_chain(label_in, label_out, crop, avoid, pad=8):
    """Filter chain blurring every ``avoid`` box the ``crop`` (w, h, x, y)
    still covers, in the crop's own pixels: split/crop/gblur/overlay per box.
    ``(chain, label)``: the chain text and the label it ends on."""
    cw, ch, cx, cy = crop
    chain, cur, i = "", label_in, 0
    for ax, ay, aw, ah in avoid:
        x0, y0 = max(0, ax - pad - cx), max(0, ay - pad - cy)
        x1, y1 = min(cw, ax + aw + pad - cx), min(ch, ay + ah + pad - cy)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        x0, y0 = x0 - x0 % 2, y0 - y0 % 2
        w, h = _even(x1 - x0), _even(y1 - y0)
        nxt = f"{label_out}{i}"
        chain += (f"[{cur}]split=2[{nxt}a][{nxt}b];"
                  f"[{nxt}b]crop=w={w}:h={h}:x={x0}:y={y0},gblur=sigma=18[{nxt}c];"
                  f"[{nxt}a][{nxt}c]overlay=x={x0}:y={y0}[{nxt}];")
        cur, i = nxt, i + 1
    return chain, cur


def cam_sharpen(upscale):
    """An ``unsharp`` for the camera band, or "" when it is barely enlarged.

    A stream's webcam is a small box, so the band blows it up ~2x and the face
    goes soft. Luma only (sharpening chroma brings out colour blocking from
    the stream's compression), stronger the more the box is enlarged, capped
    so skin and compression noise do not turn crunchy."""
    if upscale < 1.2:
        return ""
    amount = round(min(0.9, 0.35 + 0.35 * (upscale - 1.2)), 2)
    return f",unsharp=5:5:{amount}:5:5:0"


def cam_window(box, orig_w, orig_h, out_w=1080, out_h=1920, cam_ratio=CAM_RATIO):
    """How the camera is placed: ``(band_h, win_w, win_h)``.

    A webcam big enough fills a full-width band of ``cam_ratio``. A small one
    would be enlarged past ``CAM_MAX_UPSCALE`` and go soft, so it is shown as a
    smaller window instead (its own aspect, at most that enlargement, centred
    in a shorter band over a blurred copy of itself), and the gameplay takes
    the height it frees. The band never drops below ``CAM_MIN_RATIO``."""
    cam_h = _even(out_h * cam_ratio)
    cw, _, _, _ = cam_crop(box, orig_w, orig_h, out_w / float(cam_h))
    if out_w / float(cw) <= CAM_MAX_UPSCALE:
        return cam_h, out_w, cam_h
    _, _, bw, bh = box
    aspect = (0.96 * bw) / float(0.96 * bh)
    win_w = _even(min(out_w, 0.96 * bw * CAM_MAX_UPSCALE))
    win_h = _even(win_w / aspect)
    floor = _even(out_h * CAM_MIN_RATIO)
    if win_h < floor:                    # a very wide camera: keep a usable band
        win_h = floor
        win_w = _even(min(out_w, win_h * aspect))
    win_h = min(win_h, cam_h)
    win_w = _even(min(win_w, out_w, win_h * aspect))
    return win_h, win_w, win_h


def stack_graph(orig_w, orig_h, box, out_w=1080, out_h=1920, cam_ratio=CAM_RATIO, avoid=()):
    """Filter graph: camera band on top (sharpened when enlarged), gameplay
    below, ``[v]`` out. See ``cam_window`` for a small webcam; ``avoid``: the
    stream's overlays the gameplay window steers off, blurred where it cannot."""
    band_h, win_w, win_h = cam_window(box, orig_w, orig_h, out_w, out_h, cam_ratio)
    game_h = out_h - band_h
    cw, ch, cx, cy = cam_crop(box, orig_w, orig_h, win_w / float(win_h))
    gw, gh, gx, gy = game_crop(box, orig_w, orig_h, out_w / float(game_h), avoid)
    blur, glabel = blur_chain("g0", "gb", (gw, gh, gx, gy), avoid)
    sharpen = cam_sharpen(win_w / float(cw))
    cam = f"crop=w={cw}:h={ch}:x={cx}:y={cy}"
    if win_w >= out_w:
        top = f"[c]{cam},scale={out_w}:{band_h}:flags=lanczos{sharpen}[cam];"
    else:
        # The window over a darkened, blurred fill of the same camera.
        top = (f"[c]{cam},split=2[cw][cb];"
               f"[cb]scale={out_w}:{band_h}:force_original_aspect_ratio=increase,"
               f"crop={out_w}:{band_h},gblur=sigma=30,eq=brightness=-0.12[bg];"
               f"[cw]scale={win_w}:{win_h}:flags=lanczos{sharpen}[win];"
               f"[bg][win]overlay=x={(out_w - win_w) // 2}:y=0[cam];")
    return ("[0:v]split=2[c][g];" + top +
            f"[g]crop=w={gw}:h={gh}:x={gx}:y={gy}[g0];" + blur +
            f"[{glabel}]scale={out_w}:{game_h}:flags=lanczos[game];"
            f"[cam][game]vstack=inputs=2,setsar=1[v]")


def edges(profile, lo, hi):
    """Index of the strongest value of ``profile`` in [lo, hi), or None when
    nothing stands out (a peak under twice the window's median is texture,
    not a border)."""
    lo, hi = max(0, int(lo)), min(len(profile), int(hi))
    if hi - lo < 2:
        return None
    window = sorted(profile[lo:hi])
    best = lo + int(max(range(hi - lo), key=lambda i: profile[lo + i]))
    median = window[len(window) // 2]
    if profile[best] <= 0 or profile[best] < 2.0 * median:
        return None
    return best


def snap_box(box, row_edge, col_edge, frame_w, frame_h, reach=None):
    """``box`` moved onto the webcam's own border.

    camera_inset grows a 16:9 box from the face, which on a stream overlay
    takes in what sits around the camera (a follower counter above it, the
    game's menu beside it). The camera's border is the one edge that stays put
    while the picture on both sides changes, so the time-averaged gradient
    peaks on it: ``row_edge[r]`` is that average between rows r-1 and r over
    the box's columns, ``col_edge[c]`` the same across columns. A border that
    cannot be found, or a result far from the estimate, keeps the estimate.

    ``reach`` (share of the box's size): look only that far either side of
    each edge. For a box that is already close (clip_box: the outline of the
    people the camera clips), so a stream caption under the camera, whose
    letters are edges that stay put too, is never taken for its border."""
    x, y, w, h = box
    if reach:
        rh, rw = reach * h, reach * w
        top = 0 if y <= 2 else edges(row_edge, y - rh, y + rh)
        bottom = frame_h if y + h >= frame_h - 2 else edges(row_edge, y + h - rh, y + h + rh)
        left = 0 if x <= 2 else edges(col_edge, x - rw, x + rw)
        right = frame_w if x + w >= frame_w - 2 else edges(col_edge, x + w - rw, x + w + rw)
    else:
        top = edges(row_edge, y - 0.6 * h, y + 0.4 * h)
        bottom = edges(row_edge, y + 0.6 * h, y + h + 0.6 * h)
        left = 0 if x <= 2 else edges(col_edge, x - 0.4 * w, x + 0.4 * w)
        right = frame_w if x + w >= frame_w - 2 else edges(col_edge, x + 0.6 * w, x + w + 0.6 * w)
    if None in (top, bottom, left, right):
        return box
    nw, nh = right - left, bottom - top
    if not (0.6 * w <= nw <= 1.8 * w and 0.6 * h <= nh <= 1.8 * h and 1.1 <= nw / nh <= 2.4):
        return box
    return (int(left), int(top), int(nw), int(nh))


def edge_profiles(video_path, box, samples=12):
    """Time-averaged row and column gradients around ``box`` (see snap_box)."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(video_path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        x, y, w, h = box
        c0, c1 = max(0, int(x + 0.15 * w)), min(fw, int(x + 0.85 * w))
        r0, r1 = max(0, int(y + 0.15 * h)), min(fh, int(y + 0.85 * h))
        rows, cols, n = np.zeros(fh), np.zeros(fw), 0
        for i in range(samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / samples))
            ok, frame = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
            rows[1:] += np.abs(np.diff(g[:, c0:c1], axis=0)).mean(axis=1)
            cols[1:] += np.abs(np.diff(g[r0:r1, :], axis=1)).mean(axis=0)
            n += 1
    finally:
        cap.release()
    if not n:
        return None
    return rows / n, cols / n, fw, fh


def detect(clip_path):
    """The webcam box (x, y, w, h) in a horizontal clip, snapped to its
    border, or None when there is no usable webcam."""
    import camera_inset
    box = camera_inset.detect(clip_path)
    if not box:
        return None
    prof = edge_profiles(clip_path, box)
    return snap_box(box, *prof) if prof else box


# --- the webcam in a stream clip ---------------------------------------------
# camera_inset.detect looks for the biggest face or person in the whole frame.
# On a 1080p stream the webcam face is ~40 px, under the face detector's reach
# (BlazeFace shrinks its input to 128 px), and the person detector then
# returns the game character in the middle of the screen: 3 of 4 clips of a
# webcam stream came back without a webcam. So the webcam is looked for in the
# four corners only, with every person YOLO finds there, and the one who stays
# put across the clip's samples is the streamer (game characters move). The
# overlay holds still within a clip but can change size between parts of a
# stream, so this runs per clip, never once per stream.
CORNER_W, CORNER_H = 0.36, 0.45   # corner search region, fraction of the frame
CLIP_SAMPLES = 12
CLIP_MIN_HITS = 0.5               # share of samples the streamer must be found in
SNAP_REACH = 0.15                 # clip_box's people outline is near the border already


def corner_regions(fw, fh):
    cw, ch = int(fw * CORNER_W), int(fh * CORNER_H)
    return {"tl": (0, 0, cw, ch), "tr": (fw - cw, 0, cw, ch),
            "bl": (0, fh - ch, cw, ch), "br": (fw - cw, fh - ch, cw, ch)}


def people_in(frame, region):
    """Every person YOLO finds in ``region`` (frame coordinates, full boxes)."""
    import main as m
    x0, y0, cw, ch = region
    crop = frame[y0:y0 + ch, x0:x0 + cw]
    if crop.size == 0:
        return []
    with m.DETECT_LOCK:
        results = m.model(crop, verbose=False, classes=[0], imgsz=640)
    out = []
    for result in results or []:
        for b in result.boxes:
            if float(b.conf[0]) < 0.35:
                continue
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            out.append((x0 + x1, y0 + y1, x2 - x1, y2 - y1))
    return out


def anchored_people(per_frame, fw, fh, min_frames, bin_px=48):
    """``[(person box, frames it was in)]`` for every person who sits in the
    same place in at least ``min_frames`` frames, most frames first.

    ``per_frame`` is one list of person boxes per sampled frame. People on a
    webcam stay put while game characters move, so centres are binned, each
    bin counted once per frame; a bin and its neighbours make one person (a
    seated person drifts across a bin border)."""
    import numpy as np
    counts, members = {}, {}
    for boxes in per_frame:
        seen = set()
        for bx in boxes:
            if bx[3] > fh * 0.35:
                continue        # bigger than any webcam: the game
            key = (int((bx[0] + bx[2] / 2) // bin_px), int((bx[1] + bx[3] / 2) // bin_px))
            members.setdefault(key, []).append(bx)
            if key not in seen:
                counts[key] = counts.get(key, 0) + 1
                seen.add(key)
    out, taken = [], set()
    for k in sorted(counts, key=lambda k: -counts[k]):
        if counts[k] < min_frames:
            break
        if k in taken:
            continue
        group = {(k[0] + i, k[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)} - taken
        taken |= group
        near = [bx for g in group for bx in members.get(g, [])]
        out.append((tuple(float(v) for v in np.median(np.array(near), axis=0)), counts[k]))
    return out


GROUP_MIN_SHARE = 0.75   # a webcam guest is seen nearly as often as the streamer
GROUP_GAP = 0.04         # share of the frame width between two people in one webcam


def webcam_group(seated, fw):
    """The people of ``anchored_people`` that make one webcam: the one seen
    most, plus everyone seen nearly as often (``GROUP_MIN_SHARE``) whose box
    touches the group's (within ``GROUP_GAP`` of the width). A game character
    that stands still in a cutscene is anchored too, but is seen less often
    and stands apart from the camera, so it does not stretch the box."""
    if not seated:
        return []
    best = seated[0][1]
    group = [seated[0][0]]
    rest = [p for p, n in seated[1:] if n >= best * GROUP_MIN_SHARE]
    gap = fw * GROUP_GAP
    grew = True
    while grew and rest:
        grew = False
        x1 = min(p[0] for p in group) - gap
        y1 = min(p[1] for p in group) - gap
        x2 = max(p[0] + p[2] for p in group) + gap
        y2 = max(p[1] + p[3] for p in group) + gap
        for p in list(rest):
            if p[0] < x2 and p[0] + p[2] > x1 and p[1] < y2 and p[1] + p[3] > y1:
                group.append(p)
                rest.remove(p)
                grew = True
    return group


def cam_from_people(people, fw, fh, margin=0.2):
    """The webcam rectangle around everyone seated in it: their outline,
    pinned to the frame edges it is near, or None when that is not exactly
    one corner (an overlay sits in a corner; people spread over the middle
    of the frame are a full-screen camera)."""
    x1 = min(p[0] for p in people)
    y1 = min(p[1] for p in people)
    x2 = max(p[0] + p[2] for p in people)
    y2 = max(p[1] + p[3] for p in people)
    if x1 <= fw * margin:
        x1 = 0
    if x2 >= fw * (1 - margin):
        x2 = fw
    if y1 <= fh * margin:
        y1 = 0
    if y2 >= fh * (1 - margin):
        y2 = fh
    if not ((x1 == 0) != (x2 == fw) and (y1 == 0) != (y2 == fh)):
        return None     # not in a corner: a full-screen camera, not an overlay
    return (int(x1), int(y1), int(x2 - x1), int(y2 - y1))


def _probe_frames(source, times):
    import cv2
    cap = cv2.VideoCapture(source)
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                yield frame
    finally:
        cap.release()


def clip_box(clip_path, samples=CLIP_SAMPLES):
    """The webcam box (x, y, w, h) in a horizontal clip, snapped to its
    border, or None: the person who stays put in one corner across the clip's
    samples (``anchored_people``): the outline of everyone seated there,
    pinned to its corner and snapped to the webcam's border."""
    import camera_inset
    import shorts_variants
    fw, fh, _, duration = shorts_variants.probe(clip_path)
    if not duration:
        return None
    times = [duration * (i + 0.5) / samples for i in range(samples)]
    regions = corner_regions(fw, fh)
    found = {k: [] for k in regions}
    for frame in _probe_frames(clip_path, times):
        for k, region in regions.items():
            found[k].append(people_in(frame, region))
    need = max(3, int(samples * CLIP_MIN_HITS))
    seated = {k: anchored_people(v, fw, fh, need) for k, v in found.items()}
    hits = [k for k in regions if seated[k]]
    if not hits:
        return None
    corner = max(hits, key=lambda k: seated[k][0][1])
    box = cam_from_people(webcam_group(seated[corner], fw), fw, fh)
    if not box:
        return None
    if not camera_inset.usable(box, fh):
        return None
    prof = edge_profiles(clip_path, box)
    return snap_box(box, *prof, reach=SNAP_REACH) if prof else box


def frame(source, start, end, work, out_w=1080, out_h=1920):
    """The streamer-template clip of [start, end] of ``source``, or None when
    the stretch has no usable webcam. Returns (path, camera band height).
    The webcam is found by ``clip_box`` (the person who stays put in a
    corner), else by camera_inset's whole-frame ``detect``."""
    import os
    import shorts_variants
    os.makedirs(work, exist_ok=True)
    w, h, fps, duration = shorts_variants.probe(source)
    if w <= h or start is None or end is None or end <= start:
        return None  # already vertical, or no span: nothing to stack
    horiz = os.path.join(work, "horizontal.mp4")
    shorts_variants.cut(source, [(max(0.0, start), min(duration, end))], horiz, fps)
    box = clip_box(horiz) or detect(horiz)
    if not box:
        return None
    out = os.path.join(work, "template.mp4")
    render(horiz, out, box, w, h, out_w, out_h, avoid=_overlays_or_none(horiz, box))
    return out, cam_window(box, w, h, out_w, out_h)[0]


# --- gameplay only ------------------------------------------------------------
# A moment worth keeping whose webcam shows something the Short must not (the
# streamer smoking): the game alone, the webcam cropped out. A 4:5 window of
# the game, full source height, on the side away from the webcam, centred over
# a blurred, darkened fill of itself.
GAME_ONLY_ASPECT = 4 / 5.0


def _overlays_or_none(clip_path, box):
    """``overlay_boxes``, or () when they cannot be found (the template still
    renders, as it did before overlays were looked for)."""
    try:
        found = overlay_boxes(clip_path, box)
    except Exception as e:      # noqa: BLE001 - an aid, never a reason to fail
        print(f"overlay search failed ({type(e).__name__}); none avoided")
        return ()
    if found:
        print(f"stream overlays to keep out of the gameplay: {found}")
    return tuple(found)


def gameplay_graph(orig_w, orig_h, box, out_w=1080, out_h=1920, avoid=()):
    win_h = _even(out_w / GAME_ONLY_ASPECT)
    # Without a webcam box the window is centred on the frame (game_crop).
    gw, gh, gx, gy = game_crop(box, orig_w, orig_h, GAME_ONLY_ASPECT, avoid)
    blur, glabel = blur_chain("g0", "gb", (gw, gh, gx, gy), avoid)
    crop = f"crop=w={gw}:h={gh}:x={gx}:y={gy}"
    return (f"[0:v]{crop}[g0];{blur}[{glabel}]split=2[a][b];"
            f"[b]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},gblur=sigma=30,eq=brightness=-0.15[bg];"
            f"[a]scale={out_w}:{win_h}:flags=lanczos[win];"
            f"[bg][win]overlay=x=0:y={(out_h - win_h) // 2},setsar=1[v]")


def frame_gameplay(source, start, end, work, out_w=1080, out_h=1920):
    """The gameplay-only clip of [start, end], or None. Returns (path, 0)."""
    import os
    import shorts_variants
    os.makedirs(work, exist_ok=True)
    w, h, fps, duration = shorts_variants.probe(source)
    if w <= h or start is None or end is None or end <= start:
        return None
    horiz = os.path.join(work, "horizontal.mp4")
    shorts_variants.cut(source, [(max(0.0, start), min(duration, end))], horiz, fps)
    box = clip_box(horiz) or detect(horiz)
    out = os.path.join(work, "gameplay.mp4")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", horiz, "-filter_complex",
                        gameplay_graph(w, h, box, out_w, out_h, _overlays_or_none(horiz, box)),
                        "-map", "[v]", "-map", "0:a?",
                        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-c:a", "copy",
                        out], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-800:]}")
    return out, 0


def render(src, out, box, orig_w, orig_h, out_w=1080, out_h=1920, avoid=()):
    """Write the stacked vertical clip (audio copied)."""
    graph = stack_graph(orig_w, orig_h, box, out_w, out_h, avoid=avoid)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-filter_complex", graph,
                        "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-crf", "16",
                        "-preset", "veryfast", "-c:a", "copy", out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-800:]}")
