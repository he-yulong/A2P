# A2P/test.py
import numpy as np
import torch
import torch.nn as nn

from speech2gesture import Speech2Gesture_G
from pats_master.data import Data
from standardizational_index import get_mean_std_necksub
from evaluation import compute_pck

SPEAKER = 'shelly'
PATS_PATH = f'./pats/{SPEAKER}/pats/data'
MODEL_PATH_G = f'./save/{SPEAKER}/gen_epoch100.pt'

common_kwargs = dict(
    path2data=PATS_PATH,
    speaker=[SPEAKER],
    modalities=['pose/data', 'audio/log_mel_512'],
    fs_new=[15, 15],
    batch_size=4,
    window_hop=5
)

dataloader = Data(**common_kwargs)

# generator
generator = Speech2Gesture_G()
generator.load_state_dict(torch.load(MODEL_PATH_G, weights_only=True))

### testing
L1_loss_sum = 0.
pck_sum_alpha01 = 0.
pck_sum_alpha02 = 0.
criterion = nn.L1Loss()

pose_mean, pose_std = get_mean_std_necksub(dataloader)

with torch.no_grad():
    for ibatch, batch in enumerate(dataloader.test, 1):
        audio = batch['audio/log_mel_512'].type(torch.FloatTensor)
        real_pose = batch['pose/data']
        real_pose_norm = real_pose.reshape(real_pose.shape[0], real_pose.shape[1], 2, -1)
        real_neck = real_pose_norm[:, :, :, 0].reshape(real_pose_norm.shape[0], real_pose_norm.shape[1], 2, 1)
        real_pose_norm = real_pose_norm - real_neck
        real_pose = real_pose_norm
        real_pose_norm = real_pose_norm.reshape(real_pose_norm.shape[0], real_pose_norm.shape[1], -1)
        real_pose_norm = (real_pose_norm - pose_mean) / pose_std

        generated_pose_norm, _ = generator(audio)
        generated_pose = generated_pose_norm * pose_std + pose_mean

        # ---- L1 loss (normalized space) ----
        L1_loss_sum += criterion(real_pose_norm, generated_pose_norm)

        # ---- For PCK: use denormalized poses ----
        generated_pose_xy = generated_pose.reshape(generated_pose.shape[0], generated_pose.shape[1], 2, -1)
        gp = torch.flatten(generated_pose_xy, start_dim=0, end_dim=1).numpy()

        real_pose_xy = real_pose.reshape(real_pose.shape[0], real_pose.shape[1], 2, -1)
        rp = torch.flatten(real_pose_xy, start_dim=0, end_dim=1).numpy()

        # Compute PCK for α=0.1 and α=0.2
        pck_alpha01 = compute_pck(gp, rp, alpha=0.1)
        pck_alpha02 = compute_pck(gp, rp, alpha=0.2)

        pck_sum_alpha01 += pck_alpha01
        pck_sum_alpha02 += pck_alpha02

# ---- Final results ----
avg_pck = (pck_sum_alpha01 + pck_sum_alpha02) / (2 * ibatch) * 100  # percentage
avg_l1 = L1_loss_sum / ibatch

print(f'Average L1 loss: {avg_l1:.4f}')
print(f'Average PCK (α=0.1 & 0.2): {avg_pck:.2f}%')
