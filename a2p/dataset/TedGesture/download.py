from a2p.dataset.EMTD.download import download_all

def read_urls(txt_file):
    """Read a list of URLs from a text file."""
    urls = []
    with open(txt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):  # skip blanks & comments
                urls.append(line)
    return urls

def main():
    # TODO: embed this file into the a2p package and use argparse
    # url_file = f"video_ids.txt"
    # save_dir = "ori_video_dir"

    url_file = "C:/dev/audio2upperbody/code/notebooks/missing_videos.txt"
    save_dir = "missing_videos"

    urls = read_urls(url_file)
    ok, bad = download_all(urls, save_dir)
    print(f"\nDone. Success: {ok}/{len(urls)}")
    if bad:
        print("Failed URLs:")
        for u in bad:
            print("  ", u)


if __name__ == "__main__":
    # Make sure you’re using yt-dlp (not old youtube-dl)
    # pip install -U yt-dlp
    # and have ffmpeg in PATH
    main()
