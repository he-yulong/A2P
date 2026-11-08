# a2p/dataset/PATS/slice.py
import os
import pandas as pd
import numpy as np
from a2p.dataset.EMTD.slice import run_all, get_video_id
from datetime import datetime

# version 1.1: support up to 9 fractional digits in timecode
# def parse_timecode(tc: str) -> float:
#     """Convert timecode 'HH:MM:SS.xxx' into seconds (float)."""
#     t = datetime.strptime(tc, "%H:%M:%S.%f")
#     return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6

# version 1.2: truncate to 6-digit microsecond precision if more fractional digits are given
# def parse_timecode(tc: str) -> float:
#     """Convert timecode 'HH:MM:SS.fffffffff' into seconds (float). Truncate to 6-digit microsecond precision."""
#     if '.' in tc:
#         base, frac = tc.split('.')
#         frac = frac[:6].ljust(6, '0')  # ensure exactly 6 digits
#         tc_fixed = f"{base}.{frac}"
#     else:
#         tc_fixed = tc + ".000000"
#
#     t = datetime.strptime(tc_fixed, "%H:%M:%S.%f")
#     return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6

import math
from datetime import datetime

def parse_timecode_start(tc: str) -> float:
    """
    Parse start timecode and round UP to nearest 0.1 second.
    Example: '00:02:49.133333445' → 169.2
    """
    if '.' in tc:
        base, frac = tc.split('.')
        frac_float = float('0.' + frac)
    else:
        base = tc
        frac_float = 0.0

    t = datetime.strptime(base, "%H:%M:%S")
    total_sec = t.hour * 3600 + t.minute * 60 + t.second + frac_float
    return math.ceil(total_sec * 10) / 10.0


def parse_timecode_end(tc: str) -> float:
    """
    Parse end timecode and round DOWN to nearest 0.1 second.
    Example: '00:03:25.533333301' → 205.5
    """
    if '.' in tc:
        base, frac = tc.split('.')
        frac_float = float('0.' + frac)
    else:
        base = tc
        frac_float = 0.0

    t = datetime.strptime(base, "%H:%M:%S")
    total_sec = t.hour * 3600 + t.minute * 60 + t.second + frac_float
    return math.floor(total_sec * 10) / 10.0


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
            # dur = parse_timecode(end_t) - parse_timecode(start_t)
            dur = parse_timecode_start(end_t) - parse_timecode_end(start_t)
        except Exception as e:
            print(e)
            continue

        if dur < min_dur:
            continue

        input_fp = os.path.join(ori_video_dir, f"{vid}.mp4")
        output_fp = os.path.join(output_dir, f"{idx:03d}_{vid}.mp4")

        if os.path.exists(input_fp):
            jobs.append((input_fp, start_t, end_t, output_fp))
    return jobs


def main():
    speaker = "huckabee"
    ori_video_dir = f"ori_video_dir_{speaker}"
    output_dir = "temp"
    csv_file = f"{speaker}_intervals.txt"

    jobs = build_split_jobs(csv_file, ori_video_dir, output_dir)
    print(f"Found {len(jobs)} video segments to process")

    results = run_all(jobs, workers=4)

    print("\nSummary:")
    for r in results:
        print("  ", r)


if __name__ == "__main__":
    main()
