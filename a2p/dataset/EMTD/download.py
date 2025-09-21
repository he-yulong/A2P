# a2p/dataset/EMTD/download.py
import os
import subprocess
import pandas as pd
from tqdm import tqdm
from urllib.parse import urlparse, parse_qs


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')


def get_video_id(video_url):
    """Extract YouTube video ID from a URL (robust for youtu.be and youtube.com)."""
    parsed = urlparse(video_url)
    if parsed.hostname in ("youtu.be",):
        return parsed.path.lstrip("/")
    if parsed.hostname and "youtube" in parsed.hostname:
        return parse_qs(parsed.query).get("v", [None])[0]
    return None


def already_downloaded(video_url, out_dir):
    """Check if the video file already exists in save_dir."""
    vid = get_video_id(video_url)
    if not vid:
        return False
    mp4_file = os.path.join(out_dir, f"{vid}.mp4")
    return os.path.exists(mp4_file)


def build_base_cmd(video_url, out_dir):
    """Construct the base yt-dlp command."""
    return [
        "yt-dlp",
        "-N", "8",  # parallel connections
        "--concurrent-fragments", "8",
        "--force-ipv4",
        "--no-part",
        "--retries", "10",
        "--fragment-retries", "15",
        "--retry-sleep", "exp=1:30",
        "-f", "bv*+ba/b",  # best video+audio
        "--merge-output-format", "mp4",
        "-o", os.path.join(out_dir, "%(id)s.%(ext)s"),
        video_url,
    ]


def run_command(cmd):
    """Run a shell command and return CompletedProcess."""
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")


def try_base_download(video_url, out_dir):
    """Try the default download command."""
    cmd = build_base_cmd(video_url, out_dir)
    result = run_command(cmd)
    return result.returncode == 0, result


def try_fallback_recode(video_url, out_dir):
    """Fallback: force re-encode if merge failed or format mismatch."""
    base_cmd = build_base_cmd(video_url, out_dir)
    fallback_cmd = [c for c in base_cmd if c not in ["--merge-output-format", "mp4"]]
    fallback_cmd += ["--recode-video", "mp4"]
    result = run_command(fallback_cmd)
    return result.returncode == 0, result


def try_with_cookies(video_url, out_dir):
    """Fallback: use browser cookies for restricted videos."""
    base_cmd = build_base_cmd(video_url, out_dir)
    cmd = base_cmd[:1] + ["--cookies-from-browser", "edge"] + base_cmd[1:]
    result = run_command(cmd)
    return result.returncode == 0, result


def print_available_formats(video_url):
    """Print available formats for manual inspection."""
    fmts = run_command(["yt-dlp", "-F", video_url])
    print(fmts.stdout or fmts.stderr)


def download_youtube_video(video_url, out_dir):
    """Download a YouTube video with multiple fallback strategies."""
    if already_downloaded(video_url, out_dir):
        print(f"Skip {video_url} (already exists)")
        return True

    ok, result = try_base_download(video_url, out_dir)
    if ok:
        print(f"OK {video_url}")
        return True

    err_msg = (result.stderr or "") + (result.stdout or "")

    if "Requested format is not available" in err_msg or "merge" in err_msg.lower():
        ok, _ = try_fallback_recode(video_url, out_dir)
        if ok:
            print(f"OK {video_url}")
            return True
    if "403" in err_msg or "fragment 1 not found" in err_msg.lower():
        ok, _ = try_with_cookies(video_url, out_dir)
        if ok:
            print(f"OK {video_url}")
            return True

    print(f"Fail to download {video_url}, error info:\n{result.stderr}")
    print_available_formats(video_url)
    return False


def read_urls(txt_file):
    """Read benchmark txt file and return unique URLs in order and drop dups."""
    df = pd.read_csv(txt_file)
    return list(dict.fromkeys(df["URL"]))


def download_all(urls, save_dir):
    """Download all videos in the list, return success count and failures."""
    os.makedirs(save_dir, exist_ok=True)
    ok_count, failed = 0, []

    for url in tqdm(urls, desc="Downloading videos", unit="video"):
        if download_youtube_video(url, save_dir):
            ok_count += 1
        else:
            failed.append(url)

    return ok_count, failed


def main():
    # TODO: embed this file into the a2p package and use argparse
    url_file = "./echomimicv2_benchmark_url+start_timecode+end_timecode_v2.txt"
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
