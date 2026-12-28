#!/usr/bin/env python3
"""Render an animated vertical (1080x1920) short from an episode.json.

Usage:
    python3 scripts/render.py episodes/<slug>/episode.json [--no-voice] [--voice NAME] [--rate +10%]

Per scene: "say" (narration), "show" (headline), optional "emoji" (one emoji used as the
scene's illustration), optional "emoji2" (a second emoji that replaces the first halfway
through the scene, so the picture keeps changing), optional "slide" (file name of a ready-made
1080x1920 slide in the episode folder, shown full-frame with only captions on top), optional
"clip" (a silent 1080x1920 animation in the episode folder, played full-frame from the scene
start and held on its last frame), optional "meow" ("start" or "end": an original synthesised
cat meow before or after that scene's narration) and optional "image" (file name inside the episode folder, used as a
full-screen background instead of the gradient).

Video features: a hard-hitting first second (big headline on screen from frame 1, punch-in
zoom and an impact sound), a punch-in on every cut, an illustration that pulses on
each caption beat and can swap mid-scene, numbers highlighted in headlines, word-by-word
captions synced to the voice, and quiet generated background music (original,
procedurally synthesised, so no copyright issues).

With voice (default) narration comes from edge-tts and word timings from its word-boundary
events. With --no-voice (or if edge-tts is missing) timings are estimated and only music plays.
Output: video.mp4 next to episode.json.
"""
import argparse
import asyncio
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 30
SR = 44100
PAD_AFTER = 0.25  # seconds after each scene's narration
WORDS_PER_SEC = 2.8
ZOOM = 0.08  # background zooms in by 8% over each scene
PUNCH_HOOK, PUNCH_CUT, PUNCH_LEN = 0.16, 0.06, 0.25  # punch-in zoom at the start / each cut

THEMES = {
    "Gut Check": {"top": (10, 70, 70), "bottom": (6, 28, 40), "accent": (120, 230, 170)},
    "Breakthrough Briefing": {"top": (30, 30, 90), "bottom": (8, 10, 35), "accent": (255, 200, 80)},
    "Heart Beat": {"top": (100, 20, 35), "bottom": (30, 6, 12), "accent": (255, 140, 150)},
    "Mind Matters": {"top": (60, 30, 100), "bottom": (18, 8, 38), "accent": (200, 160, 255)},
    "Fuel Facts": {"top": (110, 60, 10), "bottom": (35, 18, 4), "accent": (255, 190, 90)},
    "Body Shield": {"top": (10, 60, 110), "bottom": (4, 18, 40), "accent": (110, 200, 255)},
    "Med Watch": {"top": (40, 70, 40), "bottom": (10, 25, 12), "accent": (190, 240, 120)},
}
DEFAULT_THEME = {"top": (40, 40, 40), "bottom": (10, 10, 10), "accent": (255, 255, 255)}

BOLD_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
EMOJI_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",
]

_font_cache = {}


def font(size, paths=BOLD_FONTS):
    key = (size, tuple(paths))
    if key not in _font_cache:
        for p in paths:
            if Path(p).exists():
                _font_cache[key] = ImageFont.truetype(p, size)
                break
        else:
            _font_cache[key] = ImageFont.load_default(size)
    return _font_cache[key]


def wrap(draw, text, fnt, max_w):
    lines, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def ease_out(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


# ---------------------------------------------------------------- audio

def tts_available():
    try:
        import edge_tts  # noqa: F401
        return True
    except ImportError:
        return False


async def _synth(text, voice, rate, mp3_path, attempts=5):
    """Synthesize with retries: the free voice service sometimes drops connections."""
    for attempt in range(1, attempts + 1):
        try:
            return await _synth_once(text, voice, rate, mp3_path)
        except Exception as e:  # noqa: BLE001
            if attempt == attempts:
                raise
            wait = 10 * attempt
            print(f"  voice attempt {attempt} failed ({type(e).__name__}); retrying in {wait}s",
                  file=sys.stderr, flush=True)
            await asyncio.sleep(wait)


async def _synth_once(text, voice, rate, mp3_path):
    import edge_tts
    try:
        comm = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    except TypeError:  # older edge-tts versions emit word boundaries by default
        comm = edge_tts.Communicate(text, voice, rate=rate)
    words = []
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append((chunk["offset"] / 1e7, chunk["text"]))
    return words


def decode_to_array(path):
    """Decode any audio file to mono float32 at SR using ffmpeg."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                          "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def estimate_word_times(text, duration, start=0.0):
    words = text.split()
    weights = np.array([len(w) + 2 for w in words], dtype=float)
    starts = start + np.concatenate([[0], np.cumsum(weights)[:-1]]) / weights.sum() * duration
    return list(zip(starts.tolist(), words))


def align_words(text, boundaries, duration):
    """Map the narration's words (with punctuation) onto boundary timings."""
    words = text.split()
    if not boundaries:
        return estimate_word_times(text, duration)
    times = [b[0] for b in boundaries]
    if len(times) == len(words):
        return list(zip(times, words))
    # Counts differ (e.g. numbers, hyphens): stretch the boundary timeline over the words.
    idx = np.linspace(0, len(times) - 1, len(words))
    return [(float(np.interp(i, range(len(times)), times)), w) for i, w in zip(idx, words)]


def make_music(duration, seed=7):
    """Soft original ambient bed: slow pad chords plus gentle plucks."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration * SR))) / SR
    out = np.zeros_like(t)
    # A minor - F - C - G, 4 s each
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 261.63, 329.63], [196.0, 246.94, 293.66]]
    bar = 4.0
    for i, start in enumerate(np.arange(0, duration, bar)):
        ch = chords[i % 4]
        seg = (t >= start) & (t < start + bar + 1.0)
        ts = t[seg] - start
        env = np.minimum(ts / 1.2, 1.0) * np.clip((bar + 1.0 - ts) / 1.0, 0, 1)
        for f in ch:
            out[seg] += env * (np.sin(2 * np.pi * f * ts) + 0.5 * np.sin(2 * np.pi * f * 1.003 * ts)) * 0.12
        # plucks on the beat, an octave up
        for k in range(8):
            pt = start + k * 0.5
            f = ch[rng.integers(0, 3)] * 2
            ps = (t >= pt) & (t < pt + 0.6)
            tp = t[ps] - pt
            out[ps] += np.sin(2 * np.pi * f * tp) * np.exp(-tp * 7) * 0.08
    fade = np.minimum(1, np.minimum(t / 0.05, (duration - t) / 1.5))
    out *= np.clip(fade, 0, 1)
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def make_sfx(total, cut_times, seed=3):
    """Impact hit at 0 s and a short whoosh on every later scene cut (all synthesised)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(round(total * SR)), np.float32)
    # impact: falling sine thump + a short noise crack
    n = int(0.45 * SR)
    tt = np.arange(n) / SR
    freq = 50 + 110 * np.exp(-tt * 9)
    thump = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-tt * 6)
    crack = rng.standard_normal(n) * np.exp(-tt * 40) * 0.35
    hit = (thump + crack)[: len(out)]
    out[: len(hit)] += hit * 0.9
    # whoosh: band-limited noise swelling and fading
    m = int(0.28 * SR)
    tw = np.arange(m) / m
    noise = np.convolve(rng.standard_normal(m), np.ones(12) / 12, mode="same")
    whoosh = noise * np.sin(np.pi * tw) ** 2 * 0.5
    for ct in cut_times:
        a = int((ct - 0.14) * SR)
        if a < 0 or a + m > len(out):
            continue
        out[a:a + m] += whoosh
    return out


MEOW_CLASSIC = (0.78, 560, 830, 500, 0.38, 1.0, 0.0)  # duration, f0 start/peak/end, peak position, brightness, growl


def _smooth_noise(rng, n, cutoff_hz):
    k = max(1, int(SR / cutoff_hz))
    x = rng.standard_normal(n + k)
    return np.convolve(x, np.ones(k) / k, mode="same")[:n] / (1 / np.sqrt(k))


def _resonator(x, freqs, bws):
    """Time-varying 2-pole resonator (per-sample coefficients), unity-ish peak gain."""
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    r = np.exp(-np.pi * bws / SR)
    th = 2 * np.pi * freqs / SR
    a1 = 2 * r * np.cos(th)
    a2 = -r * r
    g = (1 - r)  # rough gain normalisation
    for i in range(len(x)):
        v = g[i] * x[i] + a1[i] * y1 + a2[i] * y2
        y2, y1 = y1, v
        y[i] = v
    return y


def make_meow(seed=0):
    """Original synthesised cat meow (the "classic" style Motti picked on 2026-12-27): harmonic
    source with jitter -> cat-sized formants -> soft "m" onset, open "eow", closing; small room tail."""
    dur, fs, fp, fe, pp, bright, growl = MEOW_CLASSIC
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur

    # pitch contour: smooth rise to the peak, then fall; plus jitter and a little vibrato
    rise = np.sin(0.5 * np.pi * np.clip(u / pp, 0, 1)) ** 1.3
    fall = np.clip((u - pp) / (1 - pp), 0, 1) ** 1.2
    f0 = fs + (fp - fs) * rise + (fe - fp) * fall
    f0 *= 1 + 0.012 * _smooth_noise(rng, n, 25) + 0.01 * np.sin(2 * np.pi * 6.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR

    # source: harmonics with a glottal spectral tilt (stronger tilt when the mouth is nearly shut)
    mouth = np.clip(np.sin(np.pi * np.clip((u - 0.04) / 0.92, 0, 1)) ** 0.7, 0, 1)   # 0 closed -> 1 open
    src = np.zeros(n)
    for k in range(1, 22):
        tilt = k ** -(1.6 - 0.5 * mouth * bright)
        alive = (k * f0 < SR / 2 - 500).astype(float)
        src += alive * tilt * np.sin(k * phase + 0.3 * k)
    shimmer = 1 + 0.06 * _smooth_noise(rng, n, 40)
    src *= shimmer
    if growl:
        src *= 1 - growl * (0.5 + 0.5 * np.sin(2 * np.pi * 28 * t)) * np.clip(1 - u / 0.35, 0, 1)

    # breath noise riding on the voice
    src += 0.12 * rng.standard_normal(n) * (0.4 + 0.6 * mouth)

    # formants for a small vocal tract: "m" (closed) -> "ee" -> open "a" -> "ow" (rounded)
    F1 = 450 + 1150 * mouth
    F2 = np.interp(u, [0, 0.25, 0.55, 1.0], [2100, 2700, 2000, 1500])
    F3 = np.full(n, 3800.0)
    B1 = 160 + 120 * mouth
    B2 = np.full(n, 260.0)
    B3 = np.full(n, 420.0)
    out = (_resonator(src, F1, B1) * 1.0 + _resonator(src, F2, B2) * 0.75 * (0.3 + 0.7 * mouth)
           + _resonator(src, F3, B3) * 0.3 * mouth)

    # amplitude: soft nasal onset, swell, taper as the mouth closes
    env = np.clip(u / 0.07, 0, 1) ** 1.5 * (0.35 + 0.65 * mouth) * np.clip((1 - u) / 0.18, 0, 1) ** 1.3
    out *= env

    # short room tail so it doesn't sound bone-dry
    ir_n = int(0.09 * SR)
    ir = rng.standard_normal(ir_n) * np.exp(-np.arange(ir_n) / (0.025 * SR))
    ir[0] = 0
    wet = np.convolve(out, ir)[: n + ir_n] * 0.02
    wet = np.pad(wet, (0, n + ir_n - len(wet)))
    out = np.concatenate([out, np.zeros(ir_n)]) + wet
    out -= out.mean()
    return (out / (np.abs(out).max() + 1e-9) * 0.95).astype(np.float32)


def write_wav(path, samples):
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- visuals

def gradient_bg(theme, size):
    w, h = size
    top, bot = np.array(theme["top"], float), np.array(theme["bottom"], float)
    y = np.linspace(0, 1, h)[:, None, None]
    arr = top * (1 - y) + bot * y
    arr = np.repeat(arr, w, axis=1)
    img = Image.fromarray(arr.astype(np.uint8))
    # soft glowing blobs for depth
    glow = Image.new("RGB", size, (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    acc = theme["accent"]
    for cx, cy, r, a in [(0.2, 0.25, 0.35, 0.35), (0.85, 0.6, 0.4, 0.25), (0.4, 0.9, 0.3, 0.2)]:
        col = tuple(int(c * a) for c in acc)
        gd.ellipse([w * cx - w * r, h * cy - w * r, w * cx + w * r, h * cy + w * r], fill=col)
    glow = glow.filter(ImageFilter.GaussianBlur(160))
    return Image.fromarray(np.clip(np.asarray(img, int) + np.asarray(glow, int), 0, 255).astype(np.uint8))


def image_bg(path, size):
    img = Image.open(path).convert("RGB")
    w, h = size
    scale = max(w / img.width, h / img.height)
    img = img.resize((int(img.width * scale) + 1, int(img.height * scale) + 1), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    img = img.crop((left, top, left + w, top + h))
    dark = Image.new("RGB", size, (0, 0, 0))
    return Image.blend(img, dark, 0.45)


def slide_bg(path, size):
    """A ready-made slide, scaled to the oversized zoom canvas (no darkening)."""
    return Image.open(path).convert("RGB").resize(size, Image.LANCZOS)


def render_emoji(ch, target):
    for p in EMOJI_FONTS:
        if Path(p).exists():
            try:
                fnt = ImageFont.truetype(p, 109)
                tmp = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
                ImageDraw.Draw(tmp).text((80, 80), ch, font=fnt, embedded_color=True, anchor="mm")
                bbox = tmp.getbbox()
                if not bbox:
                    return None
                tmp = tmp.crop(bbox)
                s = target / max(tmp.size)
                return tmp.resize((int(tmp.width * s), int(tmp.height * s)), Image.LANCZOS)
            except OSError:
                return None
    return None


def chunk_words(words, max_words=3, max_chars=16):
    chunks, cur = [], []
    for i, (_, w) in enumerate(words):
        cur.append(i)
        text = " ".join(words[j][1] for j in cur)
        if len(cur) >= max_words or len(text) >= max_chars or w.endswith((".", ",", "?", "!", ":")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


class Scene:
    def __init__(self, ep, idx, scene, start, duration, words, ep_dir):
        self.idx, self.scene, self.start, self.duration = idx, scene, start, duration
        self.theme = THEMES.get(ep.get("series"), DEFAULT_THEME)
        big = (int(W * (1 + ZOOM)) + 2, int(H * (1 + ZOOM)) + 2)
        img_name = scene.get("image")
        self.slide = bool(scene.get("slide")) and (ep_dir / scene["slide"]).exists()
        self.clip_path = ep_dir / scene["clip"] if scene.get("clip") and (ep_dir / scene["clip"]).exists() else None
        self.clip_proc, self.clip_idx, self.clip_frame = None, -1, None
        if self.clip_path is not None:
            self.bg = Image.new("RGB", big)
        elif self.slide:
            self.bg = slide_bg(ep_dir / scene["slide"], big)
        elif img_name and (ep_dir / img_name).exists():
            self.bg = image_bg(ep_dir / img_name, big)
        else:
            self.bg = gradient_bg(self.theme, big)
        self.hook = idx == 0
        self.emoji = render_emoji(scene["emoji"], 380) if scene.get("emoji") else None
        self.emoji2 = render_emoji(scene["emoji2"], 380) if scene.get("emoji2") else None
        self.words = [(t - start, w) for t, w in words]  # times relative to scene
        self.chunks = chunk_words(self.words)
        self.chunk_starts = [self.words[c[0]][0] for c in self.chunks]
        d = ImageDraw.Draw(self.bg)
        self.head_font = font(112 if self.hook else 88)
        self.head_lines = wrap(d, scene["show"], self.head_font, W - 140)
        while len(self.head_lines) > 3 and self.head_font.size > 52:
            self.head_font = font(self.head_font.size - 6)
            self.head_lines = wrap(d, scene["show"], self.head_font, W - 140)

    def clip_image(self, t):
        """Next frame of the scene's animation (frames are requested in order); holds the last one."""
        want = int(t * FPS)
        if self.clip_proc is None:
            self.clip_proc = subprocess.Popen(
                ["ffmpeg", "-v", "quiet", "-i", str(self.clip_path), "-vf", f"scale={W}:{H}",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        while self.clip_idx < want:
            buf = self.clip_proc.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break  # animation finished: keep showing the last frame
            self.clip_frame = Image.frombuffer("RGB", (W, H), buf, "raw", "RGB", 0, 1).copy()
            self.clip_idx += 1
        return self.clip_frame.copy() if self.clip_frame is not None else Image.new("RGB", (W, H))

    def close(self):
        if self.clip_proc is not None:
            self.clip_proc.stdout.close()
            self.clip_proc.kill()
            self.clip_proc.wait()
            self.clip_proc = None

    def frame(self, t, total_t, total_dur, n_scenes, series):
        theme, acc = self.theme, self.theme["accent"]
        if self.clip_path is not None:
            img = self.clip_image(t)
            self.draw_captions(ImageDraw.Draw(img), t, acc, 1480)
            return self.punch(img, t)
        # slow zoom: crop a shrinking window from the oversized background
        z = 1 + (0.03 if self.slide else ZOOM) * (t / max(self.duration, 0.01))
        cw, ch = self.bg.width / z, self.bg.height / z
        left, top = (self.bg.width - cw) / 2, (self.bg.height - ch) / 2
        img = self.bg.resize((W, H), Image.BILINEAR, box=(left, top, left + cw, top + ch))
        d = ImageDraw.Draw(img)
        if self.slide:
            self.draw_captions(d, t, acc, 1480)
            return self.punch(img, t)

        # top: series pill
        pf = font(40)
        label = series.upper()
        tw = d.textlength(label, font=pf)
        d.rounded_rectangle([80, 150, 80 + tw + 56, 224], radius=37, fill=acc)
        d.text((80 + 28, 187), label, font=pf, fill=theme["bottom"], anchor="lm")

        # headline: the hook is fully on screen from the first frame; later ones pop in fast.
        # Words containing a digit (numbers, percentages) are drawn in the accent colour.
        p = 1.0 if self.hook else ease_out(t / 0.2)
        hf = self.head_font
        lh = int(hf.size * 1.15)
        y = (320 if self.hook else 340) + int((1 - p) * 40)
        white = tuple(int(255 * p + c * (1 - p)) for c in theme["top"])
        hi = tuple(int(a * p + c * (1 - p)) for a, c in zip(acc, theme["top"]))
        space = d.textlength(" ", font=hf)
        for line in self.head_lines:
            ws = line.split()
            widths = [d.textlength(w, font=hf) for w in ws]
            x = (W - (sum(widths) + space * (len(ws) - 1))) / 2
            for w, wd in zip(ws, widths):
                col = hi if any(c.isdigit() for c in w) else white
                d.text((x, y), w, font=hf, fill=col, anchor="la",
                       stroke_width=5 if self.hook else 3, stroke_fill=theme["bottom"])
                x += wd + space
            y += lh

        # floating illustration
        em_src, appear = self.emoji, (0.0 if self.hook else 0.05)
        if self.emoji2 is not None and t >= self.duration / 2:
            em_src, appear = self.emoji2, self.duration / 2
        if em_src is not None:
            s = 0.6 + 0.4 * ease_out((t - appear) / 0.25)
            if self.hook and em_src is self.emoji:
                s = 1.0
            beats = [c for c in self.chunk_starts if c <= t]
            if beats:
                s *= 1 + 0.07 * math.exp(-(t - beats[-1]) * 9)
            em = em_src if abs(s - 1) < 0.001 else em_src.resize(
                (max(1, int(em_src.width * s)), max(1, int(em_src.height * s))), Image.BILINEAR)
            bob = int(math.sin(t * 2.2) * 14)
            cy = (960 if self.hook else 900) + bob
            img.paste(em, (W // 2 - em.width // 2, cy - em.height // 2), em)

        self.draw_captions(d, t, acc, 1330)

        # brand footer
        d.text((W // 2, 1700), "Mo on What's Up", font=font(46), fill=acc, anchor="ma",
               stroke_width=2, stroke_fill=theme["bottom"])
        return self.punch(img, t)

    def draw_captions(self, d, t, acc, yc):
        """Word-by-word captions, current word highlighted."""
        cur = None
        for i, (wt, _) in enumerate(self.words):
            if wt <= t:
                cur = i
        if cur is not None:
            chunk = next(c for c in self.chunks if cur in c)
            cf = font(92)
            texts = [self.words[j][1] for j in chunk]
            space = d.textlength(" ", font=cf)
            widths = [d.textlength(x, font=cf) for x in texts]
            total_w = sum(widths) + space * (len(texts) - 1)
            scale_ok = total_w <= W - 100
            if not scale_ok:
                cf = font(int(92 * (W - 100) / total_w))
                widths = [d.textlength(x, font=cf) for x in texts]
                space = d.textlength(" ", font=cf)
                total_w = sum(widths) + space * (len(texts) - 1)
            x = (W - total_w) / 2
            for j, txt, wdt in zip(chunk, texts, widths):
                active = j == cur
                col = acc if active else (255, 255, 255)
                lift = -8 if active else 0
                d.text((x, yc + lift), txt, font=cf, fill=col, anchor="ls",
                       stroke_width=7, stroke_fill=(0, 0, 0))
                x += wdt + space

    def punch(self, img, t):
        """Punch-in: the whole frame starts zoomed and snaps back (bigger on the hook)."""
        if t < PUNCH_LEN:
            k = (PUNCH_HOOK if self.hook else PUNCH_CUT) * (1 - ease_out(t / PUNCH_LEN))
            if k > 0.002:
                cw, ch = W / (1 + k), H / (1 + k)
                img = img.resize((W, H), Image.BILINEAR,
                                 box=((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2))
        return img


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--voice", default="en-US-AndrewNeural")
    ap.add_argument("--rate", default="+10%")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ep_path = Path(args.episode)
    if ep_path.is_dir():
        ep_path = ep_path / "episode.json"
    ep = json.loads(ep_path.read_text())
    ep_dir = ep_path.parent
    out_mp4 = Path(args.out) if args.out else ep_dir / "video.mp4"

    use_voice = not args.no_voice and tts_available()
    if not args.no_voice and not use_voice:
        print("edge-tts not installed; rendering without voice", file=sys.stderr)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        voice_parts, scene_words, durations, meows = [], [], [], []
        for i, sc in enumerate(ep["scenes"]):
            if use_voice:
                mp3 = tmp / f"s{i:02d}.mp3"
                print(f"  voice: scene {i + 1}", flush=True)
                bounds = asyncio.run(_synth(sc["say"], args.voice, args.rate, mp3))
                audio = decode_to_array(mp3)
                dur = len(audio) / SR
                words = align_words(sc["say"], bounds, dur)
            else:
                dur = max(1.8, len(sc["say"].split()) / WORDS_PER_SEC)
                audio = np.zeros(int(dur * SR), np.float32)
                words = estimate_word_times(sc["say"], dur)
            meow = sc.get("meow")
            if meow == "start":
                lead = 0.75
                audio = np.concatenate([np.zeros(int(lead * SR), np.float32), audio])
                words = [(wt + lead, w) for wt, w in words]
                meows.append((sum(len(a) for a in voice_parts) / SR + 0.02, i))
            audio = np.concatenate([audio, np.zeros(int(PAD_AFTER * SR), np.float32)])
            if meow == "end":
                meows.append((sum(len(a) for a in voice_parts) / SR + len(audio) / SR, i))
                audio = np.concatenate([audio, np.zeros(int(0.85 * SR), np.float32)])
            voice_parts.append(audio)
            scene_words.append(words)
            durations.append(len(audio) / SR)

        voice = np.concatenate(voice_parts)
        total = len(voice) / SR
        music = make_music(total)[: len(voice)]
        # No whoosh between scenes by default (Motti asked on 2026-12-28); "whoosh": true turns it back on.
        cut_times = np.cumsum(durations)[:-1].tolist() if ep.get("whoosh", False) else []
        sfx = make_sfx(total, cut_times)[: len(voice)]
        meow_track = np.zeros(len(voice), np.float32)
        for mt, seed in meows:
            m = make_meow(seed)
            a = int(mt * SR)
            m = m[: max(0, len(voice) - a)]
            meow_track[a:a + len(m)] += m
        # duck music under speech
        frame = int(SR * 0.05)
        env = np.sqrt(np.convolve(voice ** 2, np.ones(frame) / frame, mode="same"))
        duck = np.where(env > 0.01, 0.07, 0.14)
        duck = np.convolve(duck, np.ones(frame * 4) / (frame * 4), mode="same")
        mix = voice * (0.9 / (np.abs(voice).max() + 1e-9) if use_voice else 0) + music * duck + sfx * 0.22 + meow_track * 0.5
        wav = tmp / "mix.wav"
        write_wav(wav, mix)

        scenes, start = [], 0.0
        for i, (sc, words, dur) in enumerate(zip(ep["scenes"], scene_words, durations)):
            scenes.append(Scene(ep, i, sc, start, dur, [(start + t, w) for t, w in words], ep_dir))
            start += dur

        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error",
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-i", str(wav),
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                               "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
                               str(out_mp4)], stdin=subprocess.PIPE)
        n_frames = int(total * FPS)
        si = 0
        for f in range(n_frames):
            t = f / FPS
            while si < len(scenes) - 1 and t >= scenes[si + 1].start:
                si += 1
            sc = scenes[si]
            ff.stdin.write(sc.frame(t - sc.start, t, total, len(scenes), ep.get("series", "")).tobytes())
        ff.stdin.close()
        for sc in scenes:
            sc.close()
        if ff.wait() != 0:
            sys.exit("ffmpeg failed")

    print(f"Wrote {out_mp4} ({total:.1f}s, voice={'on' if use_voice else 'off'})")
    if total > 34:
        print("WARNING: video is longer than 34 seconds; aim for about 30", file=sys.stderr)


if __name__ == "__main__":
    main()
