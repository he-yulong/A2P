# a2v/bin/a2p_3d_infer.py
"""
wrap DiffGesture -> out: poses3d.npy [T, J, 3]
Run DiffGesture (expressive) on a single audio file -> save poses3d.npy [T, J, 3]
"""
# --- begin: path fix for pickled checkpoints expecting 'model' top-level ---
import os, sys, importlib

# Adjust this to your actual path if different:
DG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "DiffGesture"))
DG_SCRIPTS = os.path.join(DG_ROOT, "scripts")
# Ensure both roots are importable
if DG_SCRIPTS not in sys.path:
    sys.path.insert(0, DG_SCRIPTS)
if DG_ROOT not in sys.path:
    sys.path.insert(0, DG_ROOT)
# Make sure 'model' can be imported as a top-level package
try:
    import model  # noqa: F401
except ModuleNotFoundError:
    # If 'scripts.model' exists, alias it to 'model'
    try:
        mod = importlib.import_module("scripts.model")
        sys.modules["model"] = mod
    except Exception:
        # Last resort: try importing the folder directly now that DG_SCRIPTS is on sys.path
        mod = importlib.import_module("model")
        sys.modules["model"] = mod
# --- end: path fix ---
import os
import argparse
import numpy as np
import torch
import torchaudio
# from your_diffgesture_module import infer_3d   # your existing API
from DiffGesture.scripts.utils.test_utils import restore_experiment, load_mean_vectors, load_language_model
from DiffGesture.scripts.utils.common import setup_logger
from DiffGesture.scripts.utils.test_utils import load_mean_vectors
from a2v.kpt_bridge.dirvec_to_joints import dirvec_to_joints

# ====== Audio preprocessing (swap to your project's extractor if available) ======
def load_audio_and_feats(audio_path, target_sr=16000, n_mels=80, win_length=1024, hop_length=256, fmin=0, fmax=None,
                         device="cpu"):
    """
    Returns:
      waveform: (1, N) float32 in [-1,1]
      mel: (1, n_mels, Tm) float32  (if you ever want it; model currently uses in_audio only)
    """
    wav, sr = torchaudio.load(audio_path)  # (C, N)
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)  # mono
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    # Normalise peak to 0.95 to avoid clipping
    maxv = wav.abs().max().clamp(min=1e-8)
    wav = 0.95 * wav / maxv

    # Mel spectrogram (not used by the sampler in your ShortPipeline, but kept if needed)
    spec_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr, n_fft=win_length, win_length=win_length,
        hop_length=hop_length, f_min=fmin, f_max=fmax, n_mels=n_mels, center=True, power=2.0
    )
    mel = spec_fn(wav.float())  # (1, n_mels, Tm)
    mel = torch.log(mel.clamp(min=1e-10))

    # Move to device
    wav = wav.to(device)
    mel = mel.to(device)
    return wav, mel, target_sr


def main():
    setup_logger(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="Path to a single audio file (wav/mp3).")
    ap.add_argument("--ckpt", default="output/train_diffusion_expressive/pose_diffusion_checkpoint_499.bin")
    ap.add_argument("--out", default="poses3d.npy", help="Output .npy path [T, J, 3]")
    ap.add_argument("--motion_fps", type=int, default=None, help="Override motion FPS (else from args).")
    ap.add_argument("--n_pre_poses", type=int, default=None, help="Override number of pre-poses (else from args).")
    ap.add_argument("--speaker", default="default_speaker", help="Speaker ID tag (for future normalisation cache).")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args_cli = ap.parse_args()

    device = torch.device(args_cli.device)
    # --- Restore your experiment (same as test_expressive.py) ---
    # returns: args, diffusion, lang_model, speaker_model, pose_dim
    args, diffusion, lang_model, speaker_model, pose_dim = restore_experiment(args_cli.ckpt, device)

    # Optional: refresh language model from cached vocab (kept for parity; we won't use it here)
    # vocab_cache_path = os.path.join("data/ted_expressive_dataset", "vocab_cache.pkl")
    # if os.path.exists(vocab_cache_path):
    #     try:
    #         lang_model = load_language_model(vocab_cache_path)
    #     except Exception:
    #         pass
    # Mean vectors (you already do this in test_expressive)
    mean_pose, mean_dir_vec = load_mean_vectors(args)  # mean_dir_vec: flat 3J array (or similar)
    # Flatten mean_dir_vec to match pose_dim and tile to frames as needed
    mean_dir_flat = np.array(mean_dir_vec, dtype=np.float32).reshape(-1)  # (pose_dim/?) -> we'll align below

    # --- Prep audio (match your training SR/hop if available in args) ---
    target_sr = getattr(args, "audio_sample_rate", 16000)
    n_mels = getattr(args, "n_mels", 80)
    win_length = getattr(args, "stft_win_length", 1024)
    hop_length = getattr(args, "stft_hop_length", 256)
    fmin = getattr(args, "fmin", 0)
    fmax = getattr(args, "fmax", None)

    wav, mel, sr = load_audio_and_feats(
        args_cli.audio, target_sr=target_sr, n_mels=n_mels,
        win_length=win_length, hop_length=hop_length, fmin=fmin, fmax=fmax, device=device
    )
    # In your ShortPipeline, diffusion.sample() uses in_audio only
    in_audio = wav  # shape (1, N)

    # --- Determine motion frame count T from audio length & fps ---
    motion_fps = int(args_cli.motion_fps or getattr(args, "motion_fps", 24))
    audio_secs = wav.shape[-1] / float(sr)
    T = max(1, int(round(audio_secs * motion_fps)))
    T = args.n_poses  # always 34 from checkpoint

    # --- Build pre_seq exactly like your ShortPipeline does, but using mean_dir_vec ---
    # ShortPipeline builds "pre_seq" with shape (B, T, pose_dim + 1)
    # and fills first n_pre_poses frames with target_dir_vec (GT) then sets indicator bit = 1
    n_pre_poses = int(args_cli.n_pre_poses or getattr(args, "n_pre_poses", 10))
    n_pre_poses = min(n_pre_poses, T)

    # Make sure we know joint layout: pose_dim should be 3*J (direction vectors)
    # Infer J and reshape helper:
    if pose_dim % 3 != 0:
        raise ValueError(f"pose_dim={pose_dim} not divisible by 3; unexpected for dir_vec.")
    J = pose_dim // 3

    # Ensure mean_dir_flat length matches pose_dim; if mean_dir_vec stored as [J,3], flatten to (pose_dim,)
    if mean_dir_flat.size != pose_dim:
        mean_dir_flat = np.resize(mean_dir_flat, (pose_dim,))  # safe fallback; ideally make it exact

    # Build pre_seq
    pre_seq = torch.zeros((1, T, pose_dim + 1), dtype=torch.float32, device=device)
    if n_pre_poses > 0:
        mean_dir_t = torch.from_numpy(mean_dir_flat).to(device).view(1, 1, pose_dim).repeat(1, n_pre_poses, 1)
        pre_seq[:, :n_pre_poses, :-1] = mean_dir_t
        pre_seq[:, :n_pre_poses, -1] = 1.0  # indicator bit

    # --- Run the diffusion sampler ---
    # API mirror: diffusion.sample(pose_dim, pre_seq, in_audio)
    with torch.no_grad():
        out_dir_vec = diffusion.sample(pose_dim, pre_seq, in_audio)  # (1, T, pose_dim)
    out_dir_vec = out_dir_vec.squeeze(0).detach().cpu().float().numpy()  # (T, pose_dim)

    # --- Reshape to (T, J, 3) and save ---
    poses3d = out_dir_vec.reshape(T, J, 3).astype("float32")
    np.save(args_cli.out, poses3d)
    print(f"[OK] saved {args_cli.out} shape={poses3d.shape} (T={T}, J={J})")

    mean_pose, mean_dir = load_mean_vectors(args)
    joints3d = dirvec_to_joints(poses3d, mean_dir.reshape(-1))
    np.save(args_cli.out.replace("poses3d", "joints3d"), joints3d)
    print(f"[OK] saved {args_cli.out.replace('poses3d', 'joints3d')} shape={joints3d.shape} (T={T}, J={J})")


if __name__ == "__main__":
    main()
