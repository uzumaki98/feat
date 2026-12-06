"""facecam_template: the streamer layout's geometry (pure helpers, no ffmpeg)."""
import facecam_template as ft

W, H = 1920, 1080
CAM = (0, 460, 390, 240)  # webcam pinned to the left edge, mid-height
BIG = (0, 300, 560, 340)  # a webcam big enough for the full-width band


def test_camera_window_stays_inside_the_webcam():
    w, h, x, y = ft.cam_crop(CAM, W, H, 1080 / 730)
    assert abs(w / h - 1080 / 730) < 0.03
    assert x >= CAM[0] and y >= CAM[1]
    assert x + w <= CAM[0] + CAM[2] and y + h <= CAM[1] + CAM[3]


def test_gameplay_window_avoids_the_webcam():
    w, h, x, y = ft.game_crop(CAM, W, H, 1080 / 1190)
    assert h == H and abs(w / h - 1080 / 1190) < 0.01
    assert x >= CAM[0] + CAM[2] and x + w <= W
    right = (1500, 400, 400, 250)
    w, h, x, y = ft.game_crop(right, W, H, 1080 / 1190)
    assert x + w <= right[0]


def test_graph_stacks_camera_over_game_at_full_height():
    g = ft.stack_graph(W, H, BIG)
    cam_h = ft._even(1920 * ft.CAM_RATIO)
    assert f"scale=1080:{cam_h}" in g and f"scale=1080:{1920 - cam_h}" in g
    assert "vstack=inputs=2" in g and g.endswith("[v]")


def test_only_the_enlarged_camera_band_is_sharpened():
    g = ft.stack_graph(W, H, BIG)              # a 560 px webcam: ~2.2x enlarged
    cam, game = g.split(";")[1], g.split(";")[2]
    assert "unsharp=5:5:0.71:5:5:0" in cam     # luma only
    assert "unsharp" not in game
    assert ft.cam_sharpen(5.0) == ",unsharp=5:5:0.9:5:5:0"   # capped
    assert ft.cam_sharpen(1.1) == ""           # barely enlarged: left alone
    assert ft.cam_sharpen(2.0) == ",unsharp=5:5:0.63:5:5:0"


def test_a_small_webcam_becomes_a_window_and_the_game_grows():
    full = ft._even(1920 * ft.CAM_RATIO)
    assert ft.cam_window(BIG, W, H) == (full, 1080, full)   # big enough: full band
    band, win_w, win_h = ft.cam_window(CAM, W, H)           # ~2.9x at full width
    assert win_w < 1080 and band == win_h < full
    assert win_w / (0.96 * 390) <= ft.CAM_MAX_UPSCALE + 0.02  # enlargement capped
    tiny = (0, 63, 231, 181)                                # ~5x at full width
    band, win_w, _ = ft.cam_window(tiny, W, H)
    assert band == ft._even(1920 * ft.CAM_MIN_RATIO)        # floor keeps a usable band
    g = ft.stack_graph(W, H, tiny)
    assert f"overlay=x={(1080 - win_w) // 2}:y=0" in g and "gblur" in g
    assert f"scale=1080:{1920 - band}" in g                  # gameplay takes the rest
    assert g.endswith("[v]")


def test_snap_box_moves_onto_the_border_or_keeps_the_estimate():
    rows = [0.0] * H
    cols = [0.0] * W
    rows[470], rows[690], cols[400] = 9.0, 9.0, 9.0
    assert ft.snap_box(CAM, rows, cols, W, H) == (0, 470, 400, 220)
    # Nothing found: the estimate stands.
    assert ft.snap_box(CAM, [0.0] * H, [0.0] * W, W, H) == CAM
    # A "border" that would make an absurd box is ignored.
    rows2 = [0.0] * H
    rows2[300], rows2[310] = 9.0, 9.0
    assert ft.snap_box(CAM, rows2, cols, W, H) == CAM



def test_the_person_who_stays_put_is_the_webcam():
    cam = [(76, 90, 177, 151), (295, 72, 137, 170)]          # streamer + guest
    frames = [cam + [(600 + 40 * i, 300, 120, 240)] for i in range(10)]   # game NPC moves
    people = ft.anchored_people(frames, W, H, 6)
    assert len(people) == 2 and all(n == 10 for _, n in people)
    assert ft.cam_from_people([p for p, _ in people], W, H) == (0, 0, 432, 242)


def test_people_in_the_middle_are_not_a_corner_webcam():
    assert ft.cam_from_people([(700, 300, 400, 300)], W, H) is None
    assert ft.cam_from_people([(1500, 800, 300, 200)], W, H) == (1500, 800, 420, 280)


def test_gameplay_graph_crops_the_webcam_out():
    g = ft.gameplay_graph(W, H, (0, 0, 432, 242))
    crop = g.split("[0:v]")[1].split(",")[0]
    x = int(crop.split("x=")[1].split(":")[0])
    assert x >= 432 and "overlay=x=0:y=" in g and g.endswith("[v]")
    assert "crop=w=864:h=1080" in ft.gameplay_graph(W, H, None)



def test_a_still_game_character_does_not_stretch_the_webcam():
    streamer = ((49, 76, 241, 166), 12)
    behind = ((234, 0, 71, 186), 12)
    npc = ((514, 314, 177, 167), 6)          # a cutscene: anchored, but apart and rarer
    group = ft.webcam_group([streamer, behind, npc], W)
    assert npc[0] not in group and len(group) == 2
    assert ft.cam_from_people(group, W, H) == (0, 0, 305, 242)
    far_guest = ((900, 60, 150, 180), 12)    # seen as often, but not beside the camera
    assert ft.webcam_group([streamer, far_guest], W) == [streamer[0]]


def test_a_short_reach_snap_ignores_a_caption_under_the_webcam():
    import numpy as np
    rows, cols = np.ones(H), np.ones(W)
    rows[244] = 30                 # the webcam's bottom border
    rows[350] = 80                 # a caption's letters, stronger, further down
    cols[433] = 30
    box = (0, 0, 433, 244)
    assert ft.snap_box(box, rows, cols, W, H, reach=0.15) == (0, 0, 433, 244)
    rows[244] = 1                  # no border near: the estimate stays
    assert ft.snap_box(box, rows, cols, W, H, reach=0.15) == box


def _overlay_frames(n=16, w=480, h=264):
    """A moving pattern (the game) with a fixed caption and a changing chat box."""
    import numpy as np
    rng = np.random.default_rng(0)
    cap = (np.indices((20, 196)).sum(0) // 4 % 2 * 255).astype(np.uint8)   # letter-like cells
    frames = []
    for i in range(n):
        yy, xx = np.mgrid[0:h, 0:w]
        f = (90 + 30 * np.sin(xx / 15.0 + i) * np.cos(yy / 21.0 - i)).astype(np.uint8)
        f[148:168, 4:200] = cap                # the caption: never moving
        g = rng.integers(0, 4, (90 // 3, 130 // 3)) * 85
        f[0:90, 345:474] = np.kron(g, np.ones((3, 3)))[:90, :129]   # chat: text that changes
        frames.append(f)
    return frames


def test_find_overlays_finds_a_fixed_caption_and_the_chat():
    boxes = ft.find_overlays(_overlay_frames())
    caption = [b for b in boxes if b[1] <= 158 <= b[1] + b[3] and b[0] < 100]
    chat = [b for b in boxes if b[0] + b[2] >= 450 and b[1] < 40]
    assert caption and chat
    assert not any(b[0] > 220 and b[1] > 120 for b in boxes)    # the game itself is not one
    assert ft.find_overlays(_overlay_frames()[:2]) == []


def test_game_crop_steers_off_overlays_and_blurs_what_it_cannot():
    cam = (0, 0, 434, 244)
    caption, chat = (0, 300, 462, 50), (1344, 0, 576, 240)
    w, h, x, y = ft.game_crop(cam, W, H, 1080 / 1320, (caption, chat))
    pad = int(W * ft.AVOID_PAD)
    assert x >= caption[0] + caption[2] + pad and x + w <= chat[0] - pad
    assert h < H                                            # zoomed in a little to fit
    assert ft.game_crop(cam, W, H, 1080 / 1320) == ft.game_crop(cam, W, H, 1080 / 1320, ())
    wide = (0, 0, 1920, 120)                                # nowhere to go: blurred
    crop = ft.game_crop(cam, W, H, 1080 / 1320, (wide,))
    chain, label = ft.blur_chain("g0", "gb", crop, (wide,))
    assert "gblur" in chain and label == "gb0"
    g = ft.stack_graph(W, H, BIG, avoid=(wide,))
    assert "gblur=sigma=18" in g and "[gb0]scale=" in g and g.endswith("[v]")
    assert ft.blur_chain("g0", "gb", crop, ()) == ("", "g0")
