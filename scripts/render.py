#!/usr/bin/env python3
"""Render a vertical (1080x1920) short from an episode.json.

Usage:
    python3 scripts/render.py episodes/<slug>/episode.json [--no-voice] [--voice NAME]

With voice (default), each scene's narration is spoken with edge-tts and the
scene lasts as long as its audio. With --no-voice (or if edge-tts is missing),
scenes are timed from word count and the audio track is silent.
Output: video.mp4 next to episode.json.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 1920
FPS = 30
PAD_AFTER = 0.35  # seconds of breathing room after each scene's narration
WORDS_PER_SEC = 2.6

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
REG_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def font(paths, size):
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def wrap_to_width(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit_text(draw, text, paths, max_w, max_h, start, minimum, spacing=1.18):
    size = start
    while size >= minimum:
        fnt = font(paths, size)
        lines = wrap_to_width(draw, text, fnt, max_w)
        line_h = int(size * spacing)
        if line_h * len(lines) <= max_h:
            return fnt, lines, line_h
        size -= 4
    fnt = font(paths, minimum)
    return fnt, wrap_to_width(draw, text, fnt, max_w), int(minimum * spacing)


def make_frame(ep, idx, scene, out_path):
    theme = THEMES.get(ep.get("series"), DEFAULT_THEME)
    img = Image.new("RGB", (W, H))
    top, bot = theme["top"], theme["bottom"]
    d = ImageDraw.Draw(img)
    for y in range(H):
        t = y / (H - 1)
        d.line([(0, y), (W, y)], fill=tuple(int(top[i] * (1 - t) + bot[i] * t) for i in range(3)))
    accent = theme["accent"]
    margin = 90

    # Series pill
    pill_font = font(BOLD_FONTS, 44)
    label = ep.get("series", "").upper()
    tw = d.textlength(label, font=pill_font)
    d.rounded_rectangle([margin, 190, margin + tw + 60, 270], radius=40, fill=accent)
    d.text((margin + 30, 230), label, font=pill_font, fill=bot, anchor="lm")

    # Progress dots
    n = len(ep["scenes"])
    dot_w = (W - 2 * margin - (n - 1) * 12) / n
    for i in range(n):
        x0 = margin + i * (dot_w + 12)
        d.rounded_rectangle([x0, 310, x0 + dot_w, 320], radius=5,
                            fill=accent if i <= idx else (255, 255, 255, 60))

    # Main on-screen text (centered block)
    max_w = W - 2 * margin
    fnt, lines, lh = fit_text(d, scene["show"], BOLD_FONTS, max_w, 700, 104, 56)
    block_h = lh * len(lines)
    y = 860 - block_h // 2
    for line in lines:
        d.text((W // 2, y), line, font=fnt, fill=(255, 255, 255), anchor="ma")
        y += lh
    d.rectangle([W // 2 - 80, y + 30, W // 2 + 80, y + 38], fill=accent)

    # Subtitle (narration) near bottom, in a translucent box
    sub_font, sub_lines, sub_lh = fit_text(d, scene["say"], REG_FONTS, max_w - 60, 420, 50, 34, 1.3)
    box_h = sub_lh * len(sub_lines) + 60
    box_top = 1560 - box_h
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle([margin - 20, box_top, W - margin + 20, 1560], radius=28, fill=(0, 0, 0, 120))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    y = box_top + 30
    for line in sub_lines:
        d.text((W // 2, y), line, font=sub_font, fill=(235, 235, 235), anchor="ma")
        y += sub_lh

    # Brand footer
    d.text((W // 2, 1700), "Mo on What's Up", font=font(BOLD_FONTS, 48), fill=accent, anchor="ma")
    img.save(out_path)


def probe_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def tts(text, voice, rate, out_path):
    exe = shutil.which("edge-tts")
    cmd = [exe] if exe else [sys.executable, "-m", "edge_tts"]
    cmd += ["--voice", voice, f"--rate={rate}", "--text", text, "--write-media", str(out_path)]
    subprocess.run(cmd, check=True, capture_output=True)


def have_tts():
    if shutil.which("edge-tts"):
        return True
    try:
        import edge_tts  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--voice", default="en-US-AndrewNeural")
    ap.add_argument("--rate", default="+6%")
    args = ap.parse_args()

    ep_path = Path(args.episode)
    if ep_path.is_dir():
        ep_path = ep_path / "episode.json"
    ep = json.loads(ep_path.read_text())
    out_mp4 = ep_path.parent / "video.mp4"

    use_voice = not args.no_voice
    if use_voice and not have_tts():
        print("edge-tts not installed; rendering without voice", file=sys.stderr)
        use_voice = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clips = []
        total = 0.0
        for i, scene in enumerate(ep["scenes"]):
            png = tmp / f"s{i:02d}.png"
            make_frame(ep, i, scene, png)
            clip = tmp / f"s{i:02d}.mp4"
            if use_voice:
                mp3 = tmp / f"s{i:02d}.mp3"
                tts(scene["say"], args.voice, args.rate, mp3)
                dur = probe_duration(mp3) + PAD_AFTER
                audio_in = ["-i", str(mp3)]
                afilter = ["-af", f"apad=pad_dur={PAD_AFTER}"]
            else:
                dur = max(2.5, len(scene["say"].split()) / WORDS_PER_SEC) + PAD_AFTER
                audio_in = ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
                afilter = []
            total += dur
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS),
                            "-i", str(png), *audio_in, *afilter, "-t", f"{dur:.3f}",
                            "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage",
                            "-pix_fmt", "yuv420p", "-r", str(FPS),
                            "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
                            str(clip)], check=True)
            clips.append(clip)

        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{c}'\n" for c in clips))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out_mp4)], check=True)

    print(f"Wrote {out_mp4} ({total:.1f}s, voice={'on' if use_voice else 'off'})")
    if total > 60:
        print("WARNING: video is longer than 60 seconds", file=sys.stderr)


if __name__ == "__main__":
    main()
