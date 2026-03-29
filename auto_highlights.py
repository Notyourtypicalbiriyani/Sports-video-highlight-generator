import os
import argparse
import numpy as np
import cv2
import librosa
from moviepy.editor import VideoFileClip, concatenate_videoclips
c
# -------------------------------
# Constants
# -------------------------------
CLIP_LENGTH = 15.0  # seconds per candidate clip
CLIP_HOP = 4.0  # hop length for candidate clips
MIN_CLIP_SEP = 2.0  # minimum separation between selected clips in seconds
AUDIO_SR = 22050  # sample rate for audio processing
AUDIO_WEIGHT = 0.6  # weight of audio in final score
VIDEO_WEIGHT = 0.4  # weight of video motion in final score


# -------------------------------
# Clip selection
# -------------------------------
def select_top_clips(clips, scores, top_k=5):
    idx = np.argsort(scores)[::-1]  # descending sort
    selected = []
    for i in idx:
        s, e = clips[i]
        # avoid overlapping clips
        conflict = False
        for ss, ee, *_ in selected:
            if not (e + MIN_CLIP_SEP < ss or s > ee + MIN_CLIP_SEP):
                conflict = True
                break
        if not conflict:
            selected.append((s, e, scores[i]))
        if len(selected) >= top_k:
            break
    selected.sort(key=lambda x: x[0])
    return [(s, e) for (s, e, score) in selected]


# -------------------------------
# Compute audio energy scores
# -------------------------------
def compute_audio_scores(video_file, clips):
    audio_scores = []
    # load full audio
    video = VideoFileClip(video_file)
    audio_path = "temp_audio.wav"
    video.audio.write_audiofile(audio_path, fps=AUDIO_SR, verbose=False, logger=None)
    y, sr = librosa.load(audio_path, sr=AUDIO_SR)
    os.remove(audio_path)

    # score each clip
    for start, end in clips:
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        clip_audio = y[start_sample:end_sample]
        energy = np.sum(clip_audio ** 2)
        audio_scores.append(energy)
    return audio_scores


# -------------------------------
# Compute video motion scores
# -------------------------------
def compute_motion_scores(video_file, clips):
    motion_scores = []
    cap = cv2.VideoCapture(video_file)
    fps = cap.get(cv2.CAP_PROP_FPS)

    for start, end in clips:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        frames_to_read = int((end - start) * fps)
        ret, prev_frame = cap.read()
        if not ret:
            motion_scores.append(0)
            continue
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        motion_sum = 0
        for _ in range(frames_to_read - 1):
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(gray, prev_gray)
            motion_sum += np.sum(diff)
            prev_gray = gray
        motion_scores.append(motion_sum)
    cap.release()
    return motion_scores


# -------------------------------
# Process a single video
# -------------------------------
def process_video(video_file, out_dir, top_k=5):
    print(f"\nProcessing {video_file} ...")
    video = VideoFileClip(video_file)
    duration = video.duration
    print(f"Duration: {duration:.2f}s, FPS: {video.fps}")

    # Generate candidate clips
    clips = []
    start = 0
    while start + CLIP_LENGTH <= duration:
        clips.append((start, start + CLIP_LENGTH))
        start += CLIP_HOP
    print(f"Generated {len(clips)} candidate clips")

    # Compute scores
    audio_scores = compute_audio_scores(video_file, clips)
    motion_scores = compute_motion_scores(video_file, clips)
    # combine
    scores = [AUDIO_WEIGHT * a + VIDEO_WEIGHT * v for a, v in zip(audio_scores, motion_scores)]

    # Select top clips
    selected = select_top_clips(clips, scores, top_k=top_k)

    # Extract VideoFileClip objects
    clips_to_merge = []
    for ss, ee in selected:
        clips_to_merge.append(video.subclip(ss, ee))

    # Concatenate and write final highlight video
    if clips_to_merge:
        final_clip = concatenate_videoclips(clips_to_merge)
        os.makedirs(out_dir, exist_ok=True)
        video_name = os.path.splitext(os.path.basename(video_file))[0]
        out_path = os.path.join(out_dir, f"{video_name}_highlight.mp4")
        final_clip.write_videofile(out_path, codec="libx264", audio_codec="aac")
        print(f"Highlight saved to {out_path}")
    else:
        print("No clips selected.")

    video.close()
    for c in clips_to_merge:
        c.close()


# -------------------------------
# Main function
# -------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", type=str, default="./videos")
    parser.add_argument("--out_dir", type=str, default="./output")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    # Loop through all videos in the folder
    video_files = [os.path.join(args.videos_dir, f)
                   for f in os.listdir(args.videos_dir)
                   if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))]

    if not video_files:
        print(f"No video files found in {args.videos_dir}")
        return

    for video_file in video_files:
        process_video(video_file, args.out_dir, top_k=args.top_k)


# -------------------------------
if __name__ == "__main__":
    main()
