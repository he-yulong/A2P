# a2p/dataset/PATS/slice.py
import os
import pandas as pd
import numpy as np
from a2p.dataset.EMTD.slice import run_all, get_video_id
from datetime import datetime


def parse_timecode(tc: str) -> float:
    """Convert timecode 'HH:MM:SS.xxx' into seconds (float)."""
    t = datetime.strptime(tc, "%H:%M:%S.%f")
    return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6


def build_split_jobs(csv_file, ori_video_dir, output_dir, min_dur=4.0):
    """Read CSV and build a list of (input_fp, start, end, output_fp) jobs.
       Skip segments shorter than min_dur seconds.
    """
    df = pd.read_csv(csv_file)
    infos = np.array(df).tolist()

    jobs = []
    for idx, (url, start_t, end_t) in enumerate(infos):
        vid = get_video_id(url)
        if not vid:
            continue

        # compute duration
        try:
            dur = parse_timecode(end_t) - parse_timecode(start_t)
        except Exception:
            continue

        if dur < min_dur:
            continue

        input_fp = os.path.join(ori_video_dir, f"{vid}.mp4")
        output_fp = os.path.join(output_dir, f"{idx:03d}_{vid}.mp4")

        if os.path.exists(input_fp):
            jobs.append((input_fp, start_t, end_t, output_fp))
    return jobs


def main():
    ori_video_dir = "ori_video_dir"
    output_dir = "temp"
    csv_file = f"ted_intervals.txt"

    jobs = build_split_jobs(csv_file, ori_video_dir, output_dir)
    print(f"Found {len(jobs)} video segments to process")

    results = run_all(jobs, workers=4)

    print("\nSummary:")
    for r in results:
        print("  ", r)


if __name__ == "__main__":
    main()
