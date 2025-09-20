# A2P/train.py
import os
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from speech2gesture import Speech2Gesture_G, Speech2Gesture_D
from speech2gesture.pats_master.data import Data
from standardizational_index import get_mean_std_necksub
from funcs import pos_to_motion


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Train Speech2Gesture A2P model")
    # data
    parser.add_argument("--speaker", type=str, default="shelly", help="speaker name")
    parser.add_argument("--pats_path", type=str, default=None,
                        help="path to PATS data, default ./pats/{speaker}/pats/data")
    # training
    parser.add_argument("--root_path", type=str, default="./save", help="path to save outputs")
    parser.add_argument("--epochs", type=int, default=150, help="number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--lambda_d", type=float, default=1.0, help="weight for discriminator loss")
    parser.add_argument("--lambda_gan", type=float, default=1.0, help="weight for GAN loss")
    parser.add_argument("--window_hop", type=int, default=5, help="sliding window hop size")

    return parser.parse_args()


def build_paths(args):
    """Build all file paths for saving models and losses."""
    root = f"{args.root_path}/{args.speaker}/"
    return {
        "pats": args.pats_path or f"./pats/{args.speaker}/pats/data",
        "root": root,
        "gen": root + "gen",
        "dis": root + "dis",
        "loss": root + "loss.npy",
    }


def build_common_kwargs(args, pats_path):
    """Build kwargs dictionary for Data loader."""
    return dict(
        path2data=pats_path,
        speaker=[args.speaker],
        modalities=["pose/data", "audio/log_mel_512"],
        fs_new=[15, 15],
        batch_size=args.batch_size,
        window_hop=args.window_hop,
    )


def build_losses(device):
    """Return all loss functions on the correct device."""
    motion_regloss = nn.L1Loss().to(device)
    g_loss = nn.MSELoss().to(device)
    d_loss1 = nn.MSELoss().to(device)
    d_loss2 = nn.MSELoss().to(device)
    return motion_regloss, g_loss, d_loss1, d_loss2


def build_models(device, lr):
    """Initialize generator, discriminator, and their optimizers."""
    generator = Speech2Gesture_G().to(device)
    discriminator = Speech2Gesture_D(out_channels=64).to(device)

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=lr)
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=lr)

    return generator, discriminator, optimizer_G, optimizer_D


def normalize_poses(dataloader):
    """Compute mean/std and return list of normalized poses."""
    pose_mean, pose_std = get_mean_std_necksub(dataloader)
    norm_pose_list = []

    for batch in dataloader.train:
        pose = batch['pose/data']
        # (B, T, 2, J)
        pose = pose.reshape(pose.shape[0], pose.shape[1], 2, -1)
        # subtract neck (joint 0)
        neck = pose[:, :, :, 0].reshape(pose.shape[0], pose.shape[1], 2, 1)
        pose = pose - neck
        # flatten back
        pose = pose.reshape(pose.shape[0], pose.shape[1], -1)
        # normalize
        pose = (pose - pose_mean) / pose_std
        norm_pose_list.append(pose)

    return norm_pose_list, pose_mean, pose_std


def prepare_inputs(batch, norm_pose_list, i, device):
    """Prepare audio, real_pose, and GAN labels for one batch."""
    audio = batch['audio/log_mel_512'].to(device, dtype=torch.float32)
    real_pose = norm_pose_list[i].to(device, dtype=torch.float32)

    valid = torch.ones((real_pose.size(0), 11), device=device, dtype=torch.float32)
    fake = torch.zeros((real_pose.size(0), 11), device=device, dtype=torch.float32)

    return audio, real_pose, valid, fake


def train_generator(generator, discriminator, optimizer_G, motion_regloss, g_loss,
                    audio, real_pose, lambda_gan, valid):
    """One training step for the generator."""
    optimizer_G.zero_grad()
    fake_pose, _ = generator(audio)
    real_motion = pos_to_motion(real_pose)
    fake_motion = pos_to_motion(fake_pose)
    fake_d, _ = discriminator(fake_motion)
    G_loss = motion_regloss(real_motion, fake_motion) + lambda_gan * g_loss(fake_d, valid)
    G_loss.backward()
    optimizer_G.step()

    return G_loss, fake_motion, real_motion


def train_discriminator(discriminator, optimizer_D, d_loss1, d_loss2,
                        fake_motion, real_motion, lambda_d, valid, fake):
    """One training step for the discriminator."""
    optimizer_D.zero_grad()

    fake_d, _ = discriminator(fake_motion.detach())
    real_d, _ = discriminator(real_motion)

    real_loss = d_loss1(real_d, valid)
    fake_loss = d_loss2(fake_d, fake)
    D_loss = real_loss + lambda_d * fake_loss

    D_loss.backward()
    optimizer_D.step()

    return D_loss


def log_losses(i, G_loss, D_loss, g_loss_list, d_loss_list, log_interval=200):
    """Record losses every `log_interval` steps."""
    if (i + 1) % log_interval == 0:
        g_loss_list.append(G_loss.item())
        d_loss_list.append(D_loss.item())


if __name__ == '__main__':
    args = parse_args()
    paths = build_paths(args)
    os.makedirs(paths["root"], exist_ok=True)

    # shorter aliases
    SPEAKER = args.speaker
    PATS_PATH = paths["pats"]
    MODEL_PATH_G = paths["gen"]
    MODEL_PATH_D = paths["dis"]
    LOSS_PATH = paths["loss"]

    lr = args.lr
    n_epochs = args.epochs
    lambda_d = args.lambda_d
    lambda_gan = args.lambda_gan

    common_kwargs = build_common_kwargs(args, PATS_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # losses
    motion_regloss, g_loss, d_loss1, d_loss2 = build_losses(device)

    # models + optimizers
    generator, discriminator, optimizer_G, optimizer_D = build_models(device, lr)

    # ----------
    #  Training
    # ----------
    g_loss_list = []
    d_loss_list = []

    dataloader = Data(**common_kwargs)

    norm_pose_list, _, _ = normalize_poses(dataloader)

    for epoch in range(n_epochs):
        epoch_bar = tqdm(enumerate(dataloader.train, 0),
                         total=len(dataloader.train),
                         desc=f"Epoch {epoch + 1}/{n_epochs}",
                         ncols=120)
        for i, batch in epoch_bar:
            audio, real_pose, valid, fake = prepare_inputs(batch, norm_pose_list, i, device)
            # Train G
            G_loss, fake_motion, real_motion = train_generator(
                generator, discriminator, optimizer_G, motion_regloss, g_loss,
                audio, real_pose, lambda_gan, valid
            )
            # Train D
            D_loss = train_discriminator(
                discriminator, optimizer_D, d_loss1, d_loss2,
                fake_motion, real_motion, lambda_d, valid, fake
            )
            log_losses(i, G_loss, D_loss, g_loss_list, d_loss_list)
            # update progress bar with current losses
            epoch_bar.set_postfix({
                "D_loss": f"{D_loss.item():.4f}",
                "G_loss": f"{G_loss.item():.4f}"
            })

        print(f"Epoch {epoch + 1}/{n_epochs}: saving checkpoints...")
        torch.save(generator.state_dict(), f"{MODEL_PATH_G}_epoch{epoch + 1}.pt")
        torch.save(discriminator.state_dict(), f"{MODEL_PATH_D}_epoch{epoch + 1}.pt")
        np.save(LOSS_PATH, np.array([g_loss_list, d_loss_list]))
