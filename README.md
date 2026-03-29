# Automatic Sports Video Highlight Generator

Ever sat through a two-hour football match just to find the good bits? This tool does it for you.

Feed it a full-length sports video and it spits out a short highlight reel — automatically, without any AI training, annotations, or domain-specific tuning. It works by listening and watching: loud crowd moments and high-motion scenes tend to be the exciting ones, and that's exactly what it hunts for.

Tested result: **1 hour 40 minutes → 3 minute 45 second highlight reel** of a football match, capturing goals, tackles, counter-attacks, and crowd reactions.

---

## How it works

The system splits the video into short overlapping clips and scores each one on two things:

- **What's happening visually** — it measures how much the frames are changing. Fast movement, collisions, celebrations: high score. Players standing around: low score.
- **What's happening in the audio** — it measures RMS energy of the audio track. Crowd going wild, commentary spiking, referee whistle: high score. Quiet stretches: low score.

Both scores are normalized and combined (60% audio, 40% video by default), clips are ranked, overlapping ones are filtered out, and the top picks are stitched together in chronological order.

No machine learning. No sport-specific rules. Just signal processing.

---

## Files

- `auto_highlight_revamped.py` — the main script (use this one)
- `auto_highlights.py` — original version, kept for reference

---

## Setup

```bash
pip install opencv-python moviepy librosa numpy tqdm
```

---

## Usage

Drop your video files into a folder and run:

```bash
python auto_highlight_revamped.py --videos_dir ./videos/test --out_dir ./output --top_k 5
```

| Argument | Default | What it does |
|---|---|---|
| `--videos_dir` | `./videos/test` | Folder containing input videos |
| `--out_dir` | `./output` | Where highlights are saved |
| `--top_k` | `5` | Number of clips to include |

Output is saved as `<original_name>_highlight.mp4` in the output folder.

---

## Tuning

At the top of the script, you can adjust:

```python
CLIP_LENGTH  = 15.0   # seconds per candidate clip
CLIP_HOP     = 4.0    # how often a new clip starts
AUDIO_WEIGHT = 0.6    # how much audio contributes to the score
VIDEO_WEIGHT = 0.4    # how much motion contributes
MIN_CLIP_SEP = 2.0    # minimum gap between selected clips
```

For sports with less crowd noise (e.g. tennis), try lowering `AUDIO_WEIGHT`. For faster-paced sports, shorter `CLIP_LENGTH` gives better precision.

---

## Limitations

- Static but important moments (VAR reviews, substitutions) may be missed — low motion, low audio
- Irrelevant crowd noise can occasionally trigger false positives
- Fixed clip length means very short events might get diluted within a longer window

---

## What's next

- Optical flow instead of frame differencing for richer motion analysis
- Shot boundary detection for cleaner cuts
- Whistle and keyword detection in audio
- Real-time mode for live broadcasts

---

## About

Built as a micro-project for the Computer Vision course (221EIA019) at the College of Engineering Trivandrum, M.Tech Robotics and Automation.

**Author:** Adil Naz Muhammed | [LinkedIn](https://www.linkedin.com/in/adil-naz-muhammed) | [Email](mailto:adilnazmuhammed.mec@gmail.com)
