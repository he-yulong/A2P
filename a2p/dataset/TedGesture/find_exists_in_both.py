import csv

def load_video_ids(txt_path):
    """Load raw video ids from text file"""
    with open(txt_path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}

def load_metadata_ids(csv_path):
    """Load video ids (prefix before first '#') from metadata csv"""
    ids = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if row:
                vid = row[0].split("#")[0]  # take before '#'
                ids.add(vid)
    return ids

def main():
    txt_ids = load_video_ids("video_ids.txt")
    csv_ids = load_metadata_ids("ted-metadata.csv")

    common = sorted(txt_ids & csv_ids)
    print(f"Found {len(common)} common ids")
    for vid in common:
        print(vid)

    # Optionally save to file
    with open("common_ids.txt", "w", encoding="utf-8") as f:
        for vid in common:
            f.write(vid + "\n")

if __name__ == "__main__":
    main()
