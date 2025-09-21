# a2p/dataset/EMTD_dataset/preprocess.py
import sys
from pathlib import Path
from tqdm import tqdm
from a2p.visual.img_utils import save_video_from_cv2_list
import cv2
import numpy as np
import os
from a2p.models.dwpose.dwpose_detector import dwpose_detector as detector
from a2p.models.dwpose.util import draw_pose
import decord
from moviepy.editor import AudioFileClip, VideoFileClip
from multiprocessing.pool import ThreadPool
from a2p.io.utils import rename

SAFE_PREFIX = 'v_'


def sanitize_for_ffmpeg(path):
    """If the basename begins with '-', rename it to avoid ffmpeg treating it as an option."""
    d, name = os.path.split(path)
    if name.startswith('-'):
        safe = SAFE_PREFIX + name
        new_path = os.path.join(d, safe)
        rename(path, new_path)
        return new_path
    return path


def convert_fps(src_path, tgt_path, tgt_fps=24, tgt_sr=16000):
    os.makedirs(os.path.dirname(tgt_path), exist_ok=True)
    with VideoFileClip(src_path) as clip:
        new_clip = clip.set_fps(tgt_fps)
        if tgt_sr is not None and clip.audio is not None:
            new_clip = new_clip.set_audio(clip.audio.set_fps(tgt_sr))
        temp_audio = os.path.join(os.path.dirname(tgt_path), "__tmp_audio.m4a")
        new_clip.write_videofile(
            tgt_path,
            codec="libx264",
            audio_codec="aac",
            temp_audiofile=temp_audio,  # <- safe temp file
            remove_temp=True,
            logger=None
        )


def get_video_pose(
        video_path: str,
        sample_stride: int = 1,
        max_frame=None):
    # read input video
    vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
    sample_stride *= max(1, int(vr.get_avg_fps() / 24))

    frames = vr.get_batch(list(range(0, len(vr), sample_stride))).asnumpy()
    if max_frame is not None:
        frames = frames[0:max_frame, :, :]
    height, width, _ = frames[0].shape
    # detected_poses = [dwprocessor(frm) for frm in tqdm(frames, desc="DWPose")]
    detected_poses = [detector(frm) for frm in frames]
    detector.release_memory()

    return detected_poses, height, width, frames


def resize_and_pad(img, max_size):
    img_new = np.zeros((max_size, max_size, 3)).astype('uint8')
    imh, imw = img.shape[0], img.shape[1]
    half = max_size // 2
    if imh > imw:
        imh_new = max_size
        imw_new = int(round(imw / imh * imh_new))
        half_w = imw_new // 2
        rb, re = 0, max_size
        cb = half - half_w
        ce = cb + imw_new
    else:
        imw_new = max_size
        imh_new = int(round(imh / imw * imw_new))
        half_h = imh_new // 2
        cb, ce = 0, max_size
        rb = half - half_h
        re = rb + imh_new

    img_resize = cv2.resize(img, (imw_new, imh_new))
    img_new[rb:re, cb:ce, :] = img_resize
    return img_new


def resize_and_pad_param(imh, imw, max_size):
    half = max_size // 2
    if imh > imw:
        imh_new = max_size
        imw_new = int(round(imw / imh * imh_new))
        half_w = imw_new // 2
        rb, re = 0, max_size
        cb = half - half_w
        ce = cb + imw_new
    else:
        imw_new = max_size
        imh_new = int(round(imh / imw * imw_new))
        imh_new = max_size

        half_h = imh_new // 2
        cb, ce = 0, max_size
        rb = half - half_h
        re = rb + imh_new

    return imh_new, imw_new, rb, re, cb, ce


def get_pose_params(detected_poses, max_size, height, width):
    # pose rescale
    w_min_all, w_max_all, h_min_all, h_max_all = [], [], [], []
    mid_all = []
    for num, detected_pose in enumerate(detected_poses):
        detected_poses[num]['num'] = num
        candidate_body = detected_pose['bodies']['candidate']
        score_body = detected_pose['bodies']['score']
        candidate_face = detected_pose['faces']
        score_face = detected_pose['faces_score']

        # 选取置信度最高的face
        if candidate_face.shape[0] > 1:
            index = 0
            candidate_face = candidate_face[index]
            score_face = score_face[index]
            detected_poses[num]['faces'] = candidate_face.reshape(1, candidate_face.shape[0], candidate_face.shape[1])
            detected_poses[num]['faces_score'] = score_face.reshape(1, score_face.shape[0])
        else:
            candidate_face = candidate_face[0]

        # 选取置信度最高的body
        if score_body.shape[0] > 1:
            tmp_score = []
            for k in range(0, score_body.shape[0]):
                tmp_score.append(score_body[k].mean())
            index = np.argmax(tmp_score)
            candidate_body = candidate_body[index * 18:(index + 1) * 18, :]

        body_pose = np.concatenate((candidate_body,))
        mid_ = body_pose[1, 0]

        face_pose = candidate_face

        h_min, h_max = np.min(face_pose[:, 1]), np.max(body_pose[:7, 1])

        h_ = h_max - h_min

        mid_w = mid_
        w_min = mid_w - h_ // 2
        w_max = mid_w + h_ // 2

        w_min_all.append(w_min)
        w_max_all.append(w_max)
        h_min_all.append(h_min)
        h_max_all.append(h_max)
        mid_all.append(mid_w)

    h_min = np.min(h_min_all)
    h_max = np.max(h_max_all)
    mid = np.mean(mid_all)

    margin_ratio = 0.25
    h_margin = (h_max - h_min) * margin_ratio

    h_min = max(h_min - h_margin * 0.65, 0)
    h_max = min(h_max + h_margin * 0.5, 1)

    h_min_real = int(h_min * height)
    h_max_real = int(h_max * height)
    mid_real = int(mid * width)

    height_new = h_max_real - h_min_real + 1
    width_new = height_new
    w_min_real = mid_real - height_new // 2

    w_max_real = w_min_real + width_new
    w_min = w_min_real / width
    w_max = w_max_real / width

    imh_new, imw_new, rb, re, cb, ce = resize_and_pad_param(height_new, width_new, max_size)
    res = {'draw_pose_params': [imh_new, imw_new, rb, re, cb, ce],
           'pose_params': [w_min, w_max, h_min, h_max],
           'video_params': [h_min_real, h_max_real, w_min_real, w_max_real],
           }
    return res


def save_pose_params_item(input_items):
    detected_pose, pose_params, draw_pose_params, save_dir = input_items
    w_min, w_max, h_min, h_max = pose_params
    num = detected_pose['num']
    candidate_body = detected_pose['bodies']['candidate']
    candidate_face = detected_pose['faces'][0]
    candidate_hand = detected_pose['hands']
    candidate_body[:, 0] = (candidate_body[:, 0] - w_min) / (w_max - w_min)
    candidate_body[:, 1] = (candidate_body[:, 1] - h_min) / (h_max - h_min)
    candidate_face[:, 0] = (candidate_face[:, 0] - w_min) / (w_max - w_min)
    candidate_face[:, 1] = (candidate_face[:, 1] - h_min) / (h_max - h_min)
    candidate_hand[:, :, 0] = (candidate_hand[:, :, 0] - w_min) / (w_max - w_min)
    candidate_hand[:, :, 1] = (candidate_hand[:, :, 1] - h_min) / (h_max - h_min)
    detected_pose['bodies']['candidate'] = candidate_body
    detected_pose['faces'] = candidate_face.reshape(1, candidate_face.shape[0], candidate_face.shape[1])
    detected_pose['hands'] = candidate_hand
    detected_pose['draw_pose_params'] = draw_pose_params
    np.save(save_dir + '/' + str(num) + '.npy', detected_pose)


def save_pose_params(detected_poses, pose_params, draw_pose_params, ori_video_path):
    stem = os.path.splitext(os.path.basename(ori_video_path))[0]
    save_dir = os.path.join(base_dir, "processed", "pose", stem)
    os.makedirs(save_dir, exist_ok=True)

    input_list = []
    for i, detected_pose in enumerate(detected_poses):
        input_list.append([detected_pose, pose_params, draw_pose_params, save_dir])

    pool = ThreadPool(8)
    pool.map(save_pose_params_item, input_list)
    pool.close()
    pool.join()


def save_processed_video(ori_frames, video_params, ori_video_path, max_size):
    # e.g. EMTD_dataset/processed/video/<video_basename>
    save_dir = os.path.join(base_dir, "processed", "video")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, os.path.basename(ori_video_path))
    h_min_real, h_max_real, w_min_real, w_max_real = video_params
    video_frame_crop = []
    for img in ori_frames:
        img = img[h_min_real:h_max_real, w_min_real:w_max_real, :]
        img = resize_and_pad(img, max_size=max_size)
        video_frame_crop.append(img)
    save_video_from_cv2_list(video_frame_crop, save_path, fps=24.0, rgb2bgr=True)
    return video_frame_crop


def save_audio(ori_video_path, sub_task):
    # read audio from the 24-fps video we just wrote
    converted_path = ori_video_path.replace(sub_task, sub_task + "_24fps")

    out_dir = os.path.join(base_dir, "processed", "audio")
    os.makedirs(out_dir, exist_ok=True)

    stem, _ = os.path.splitext(os.path.basename(ori_video_path))  # <- drop ".mp4"
    # avoid leading '-' just like elsewhere
    if stem.startswith('-'):
        stem = SAFE_PREFIX + stem

    out_path = os.path.join(out_dir, f"{stem}.wav")

    # write 16 kHz wav
    with AudioFileClip(converted_path) as audio_clip:
        audio_clip.write_audiofile(out_path, fps=16000, logger=None)


def draw_pose_video(pose_params_path, save_path, max_size, ori_frames=None):
    pose_files = os.listdir(pose_params_path)
    # 生成Pose图cd pro
    output_pose_img = []
    for i in range(0, len(pose_files)):
        pose_params_path_tmp = pose_params_path + '/' + str(i) + '.npy'
        detected_pose = np.load(pose_params_path_tmp, allow_pickle=True).tolist()
        imh_new, imw_new, rb, re, cb, ce = detected_pose['draw_pose_params']
        im = draw_pose(detected_pose, imh_new, imw_new, ref_w=800)
        im = np.transpose(np.array(im), (1, 2, 0))
        img_new = np.zeros((max_size, max_size, 3)).astype('uint8')
        img_new[rb:re, cb:ce, :] = im
        if ori_frames is not None:
            img_new = img_new * 0.6 + ori_frames[i] * 0.4
            img_new = img_new.astype('uint8')
        output_pose_img.append(img_new)

    output_pose_img = np.stack(output_pose_img)
    save_video_from_cv2_list(output_pose_img, save_path, fps=24.0, rgb2bgr=True)
    print('save to ' + save_path)


def get_input_dir(base_dir, sub_task):
    """Return the input directory for the given sub_task and ensure it exists."""
    in_dir = os.path.join(base_dir, sub_task)
    os.makedirs(in_dir, exist_ok=True)
    return in_dir


def get_output_dir(base_dir, sub_task):
    """Return the output directory for 24fps-converted videos and ensure it exists."""
    new_dir = os.path.join(base_dir, sub_task + "_24fps")
    os.makedirs(new_dir, exist_ok=True)
    return new_dir


def list_video_files(in_dir, start, end):
    """List only video files in the input directory within the [start:end] range."""
    all_files = os.listdir(in_dir)[start:end]
    video_exts = (".mp4", ".mov", ".mkv", ".webm")
    return [f for f in all_files if f.lower().endswith(video_exts)]


def build_converted_path(in_path, out_dir):
    """Build the 24fps target video path (always .mp4)."""
    name = os.path.splitext(os.path.basename(in_path))[0] + ".mp4"
    return os.path.join(out_dir, name)


def prepare_video_for_processing(ori_video_path, new_dir):
    """Sanitize, convert to 24fps, and return the new path."""
    safe_path = sanitize_for_ffmpeg(ori_video_path)
    tgt_path = build_converted_path(safe_path, new_dir)
    if os.path.exists(tgt_path):
        print(f"24fps video already exists, skipping conversion: {tgt_path}")
    else:
        convert_fps(safe_path, tgt_path)
    return tgt_path


if __name__ == '__main__':
    ##################################
    # Make all paths in this script relative to the script folder (…\EMTD_dataset)
    BASE = Path(__file__).resolve().parent
    base_dir = str(BASE) + os.sep  # replaces your previous base_dir="./"
    tasks = ["temp"]

    start = 0
    process_num = 800  # 1266
    end = process_num + start
    #################################
    MAX_SIZE = 768
    visualization = True
    for sub_task in tasks:
        in_dir = get_input_dir(base_dir, sub_task)
        mp4_list = list_video_files(in_dir, start, end)
        new_dir = get_output_dir(base_dir, sub_task)
        index = 1
        for i, mp4_file in enumerate(tqdm(mp4_list, desc=f"Processing {sub_task}", unit="vid")):
            ori_video_path = os.path.join(in_dir, mp4_file)
            try:
                ori_video_path_new = prepare_video_for_processing(ori_video_path, new_dir)
                # extract pose
                detected_poses, height, width, ori_frames = get_video_pose(ori_video_path_new, max_frame=None)
                # pose parameters
                res_params = get_pose_params(detected_poses, MAX_SIZE, height, width)
                # save pose params
                save_pose_params(detected_poses, res_params['pose_params'], res_params['draw_pose_params'],
                                 ori_video_path)
                # save cropped + padded video
                video_frame_crop = save_processed_video(ori_frames, res_params['video_params'], ori_video_path,
                                                        MAX_SIZE)
                # save audio
                save_audio(ori_video_path, sub_task)

                index += 1

                if visualization:
                    stem = os.path.splitext(os.path.basename(ori_video_path))[0]
                    pose_params_path = os.path.join(base_dir, "processed", "pose", stem)
                    save_path = os.path.join("./vis_pose_results", os.path.basename(ori_video_path))
                    draw_pose_video(pose_params_path, save_path, max_size=MAX_SIZE, ori_frames=video_frame_crop)

            except Exception as e:
                print(["extract crash!", index + start, ori_video_path, start, end, str(e)])
                exit(1)

        print(["All Finished", sub_task, start, end])
