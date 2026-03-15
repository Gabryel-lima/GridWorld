#!/usr/bin/env python3
"""Quick test to generate logs and a short video without full training stack.
Generates synthetic frames, writes a TensorBoard scalar/image if possible,
and saves a GIF and MP4 using the project's visualization utilities.
"""
import os
import numpy as np
from pathlib import Path

outdir = Path('runs/exp_quick')
outdir.mkdir(parents=True, exist_ok=True)

writer = None
try:
    from tensorboardX import SummaryWriter
    writer = SummaryWriter(str(outdir))
except Exception:
    try:
        # try torch's SummaryWriter as fallback
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(outdir))
    except Exception:
        writer = None

try:
    from src.utils.visualization import save_gif, save_mp4, overlay_text_on_frames
except Exception:
    # if run from repo root, import may still work; otherwise implement minimal save
    def save_gif(frames, path, fps=10):
        import imageio
        imageio.mimsave(path, frames, fps=fps)

    def save_mp4(frames, path, fps=10):
        import imageio
        imageio.mimsave(path, frames, fps=fps)

    def overlay_text_on_frames(frames, lines):
        return frames


def make_frame(i, H=64, W=64):
    # simple animated gradient with moving square
    img = np.zeros((H, W, 3), dtype=np.uint8)
    x = int((i / 20.0) * (W - 10))
    y = int((i / 20.0) * (H - 10))
    img[y:y+10, x:x+10, 0] = 255
    img[:, :, 1] = np.linspace(0, 255, W, dtype=np.uint8)[None, :]
    img[:, :, 2] = np.linspace(255, 0, H, dtype=np.uint8)[:, None]
    return img


def main():
    n = 20
    frames = [make_frame(i) for i in range(n)]

    # overlay small text
    try:
        frames_ov = overlay_text_on_frames(frames, ["quick test", "frames: %d" % n])
    except Exception:
        frames_ov = frames

    gif_path = outdir / 'quick_test.gif'
    mp4_path = outdir / 'quick_test.mp4'

    print('Saving GIF to', gif_path)
    save_gif(frames_ov, str(gif_path), fps=8)
    print('Saving MP4 to', mp4_path)
    save_mp4(frames_ov, str(mp4_path), fps=12)

    if writer is not None:
        try:
            writer.add_scalar('quick/test_scalar', 123.0, 0)
            # add first frame as image (CHW)
            img = frames_ov[0]
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)
            # convert HWC to CHW
            img_chw = np.transpose(img, (2, 0, 1))
            writer.add_image('quick/first_frame', img_chw, 0)
            writer.close()
            print('Wrote TensorBoard data to', outdir)
        except Exception as e:
            print('Failed to write TensorBoard data:', e)
    else:
        print('TensorBoard writer not available; skipped writing events.')


if __name__ == '__main__':
    main()
