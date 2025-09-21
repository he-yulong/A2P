from pathlib import Path
import torch
from dataclasses import dataclass

REPO_ROOT = Path(__file__).resolve().parents[0]


@dataclass(frozen=True)
class VideoConst:
    FPS: int = 24


@dataclass(frozen=True)
class AudioConst:
    SAMPLE_RATE: int = 16000
    N_MELS: int = 80
    N_FFT: int = 1024


@dataclass(frozen=True)
class ModelConst:
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    DET_ONNX: str = REPO_ROOT / "manifest/DWPose/yolox_l.onnx"
    POSE_ONNX: str = REPO_ROOT / "manifest/DWPose/dw-ll_ucoco_384.onnx"
    FAST_POSE_ONNX: str = REPO_ROOT / "manifest/DWPose/dw-tt_ucoco.onnx"
