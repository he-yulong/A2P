# a2p/dataset/PATS/convert_csv_to_txt.py
import pandas as pd


def export_intervals(csv_file, out_txt, speaker_filter=None):
    # Load CSV
    df = pd.read_csv(csv_file)

    # Filter by speaker if provided
    if speaker_filter:
        df = df[df['speaker'].str.lower() == speaker_filter.lower()]

    # Prepare output lines
    lines = ["URL,Start Timecode,End Timecode"]
    for _, row in df.iterrows():
        url = row["video_link"]
        start = row["start_time"].split(" ")[1]  # take hh:mm:ss.xxx
        end = row["end_time"].split(" ")[1]
        lines.append(f"{url},{start},{end}")

    # Save
    with open(out_txt, "w") as f:
        f.write("\n".join(lines))

    print(f"Exported {len(lines) - 1} intervals to {out_txt}")


if __name__ == "__main__":
    speaker = "huckabee"
    # Example usage:
    export_intervals(
        csv_file="cmu_intervals_df.csv",
        out_txt=f"{speaker}_intervals.txt",
        speaker_filter=speaker  # change to None if you want all speakers
    )
