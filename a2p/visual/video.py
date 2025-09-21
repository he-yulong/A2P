# a2p/visual/video.py
import numpy as np
import cv2
from a2p.keypoint.mediapipe import HAND_EDGES


def draw_hand(canvas, pts_xy01, color, thickness=2, radius=3):
    H, W, _ = canvas.shape
    pts = (pts_xy01 * np.array([W - 1, H - 1])[None]).astype(int)  # [21,2] -> px
    # bones
    for a, b in HAND_EDGES:
        pa, pb = tuple(pts[a]), tuple(pts[b])
        cv2.line(canvas, pa, pb, color, thickness, lineType=cv2.LINE_AA)
    # joints
    for p in pts:
        cv2.circle(canvas, tuple(p), radius, color, -1, lineType=cv2.LINE_AA)


def save_keypoint_video(
        kp_seq: np.ndarray, out_path: str, fps: int = 24,
        size=(512, 512), bg_color=(255, 255, 255),
        audio_path: str | None = None
):
    """
    kp_seq: [T,2,21,2] normalized [0,1]
    Produces an MP4 with just the keypoints on a blank background.
    If moviepy is installed and audio_path is given, it will mux the audio track.
    """
    H, W = size[1], size[0]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
    for t in range(len(kp_seq)):
        frame = np.full((H, W, 3), bg_color, np.uint8)
        left, right = kp_seq[t, 0], kp_seq[t, 1]  # [21,2] each
        draw_hand(frame, left, (60, 90, 255))  # BGR colors
        draw_hand(frame, right, (60, 180, 60))
        vw.write(frame)
    vw.release()

    # optional: mux the original audio
    if audio_path is not None:
        try:
            from moviepy import editor as mpy
            v = mpy.VideoFileClip(out_path)
            a = mpy.AudioFileClip(audio_path).set_duration(v.duration)
            (v.set_audio(a)).write_videofile(
                out_path.replace(".mp4", "_with_audio.mp4"),
                codec="libx264", audio_codec="aac",
                temp_audiofile="__temp_aac.m4a", remove_temp=True, verbose=False, logger=None
            )
        except Exception as e:
            print(f"[warn] moviepy not available or failed to mux audio: {e}")
