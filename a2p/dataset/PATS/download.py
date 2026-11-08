from a2p.dataset.EMTD.download import read_urls, download_all


def main():
    # TODO: embed this file into the a2p package and use argparse
    speaker = "huckabee"
    url_file = f"{speaker}_intervals.txt"
    save_dir = "ori_video_dir"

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
