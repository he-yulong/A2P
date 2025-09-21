# a2p/dataset/EMTD/slice.py
import os
import cv2
import subprocess
import pandas as pd
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool
from urllib.parse import urlparse, parse_qs


# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(path):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def get_video_id(url):
    """Extract YouTube video ID from URL (works for both youtube.com and youtu.be)."""
    parsed = urlparse(url)
    if parsed.hostname in ("youtu.be",):
        return parsed.path.lstrip("/")
    if parsed.hostname and "youtube" in parsed.hostname:
        return parse_qs(parsed.query).get("v", [None])[0]
    return None


def calc_seconds(timecode, fps, offset):
    """Convert HH:MM:SS timecode into seconds with fps-based offset."""
    hours, minutes, seconds = map(float, timecode.split(":"))
    return hours * 3600 + minutes * 60 + seconds + offset


# -----------------------------
# Core splitting logic
# -----------------------------
def split_video(info):
    input_fp, start_timecode, end_timecode, output_fp = info

    # Skip if output already exists
    if os.path.exists(output_fp):
        return f"Skip {output_fp} (already exists)"

    try:
        ensure_dir(os.path.dirname(output_fp))

        cap = cv2.VideoCapture(input_fp)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        start_sec = calc_seconds(start_timecode, fps, +1 / fps * 3)
        end_sec = calc_seconds(end_timecode, fps, -1 / fps * 3)

        command = [
            "ffmpeg", "-i", input_fp,
            "-ss", str(start_sec),
            "-to", str(end_sec),
            output_fp, "-y"
        ]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")

        if result.returncode == 0:
            return f"OK {output_fp}"
        else:
            return f"Fail {output_fp}, error info:\n{result.stderr}"

    except Exception as e:
        return f"Error {output_fp}: {e}"


# -----------------------------
# Orchestration
# -----------------------------
def build_split_jobs(csv_file, ori_video_dir, output_dir):
    """Read CSV and build a list of (input_fp, start, end, output_fp) jobs."""
    df = pd.read_csv(csv_file)
    infos = np.array(df).tolist()

    jobs = []
    for idx, (url, start_t, end_t) in enumerate(infos):
        vid = get_video_id(url)
        if not vid:
            continue

        input_fp = os.path.join(ori_video_dir, f"{vid}.mp4")
        output_fp = os.path.join(output_dir, f"{idx:03d}_{vid}.mp4")

        if os.path.exists(input_fp):
            jobs.append((input_fp, start_t, end_t, output_fp))
    return jobs


def run_all(jobs, workers=4):
    """Run all split jobs with multiprocessing and tqdm progress bar."""
    ensure_dir("temp")

    results = []
    with Pool(processes=workers) as pool:
        for res in tqdm(pool.imap_unordered(split_video, jobs), total=len(jobs), desc="Slicing videos", unit="clip"):
            results.append(res)
    return results


def main():
    ori_video_dir = "ori_video_dir"
    output_dir = "temp"
    csv_file = "echomimicv2_benchmark_url+start_timecode+end_timecode_v2.txt"

    jobs = build_split_jobs(csv_file, ori_video_dir, output_dir)
    print(f"Found {len(jobs)} video segments to process")

    results = run_all(jobs, workers=4)

    print("\nSummary:")
    for r in results:
        print("  ", r)


if __name__ == "__main__":
    main()
