import pandas as pd

def frames_to_timecode(frames, fps):
    """Convert frame index to HH:MM:SS.mmm timecode."""
    seconds = frames / fps
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds * 1000) % 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def convert_ted_metadata(csv_file, out_txt):
    df = pd.read_csv(csv_file)

    lines = ["URL,Start Timecode,End Timecode"]

    for _, row in df.iterrows():
        video_id_full = row["video_id"]
        fps = float(row["fps"])

        # Split into youtube id and frame stamps
        parts = video_id_full.split("#")
        yt_id = parts[0]
        start_frame = int(parts[1][1:])  # remove leading 0 if any
        end_frame = int(parts[2][1:])

        # Convert to timecode
        start_tc = frames_to_timecode(start_frame, fps)
        end_tc = frames_to_timecode(end_frame, fps)

        # Build line
        url = f"https://www.youtube.com/watch?v={yt_id}"
        lines.append(f"{url},{start_tc},{end_tc}")

    # Save to file
    with open(out_txt, "w") as f:
        f.write("\n".join(lines))

    print(f"Exported {len(lines)-1} intervals → {out_txt}")


# Example usage
convert_ted_metadata("ted-metadata.csv", "ted_intervals.txt")
