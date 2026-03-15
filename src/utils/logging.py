from torch.utils.tensorboard import SummaryWriter
import os
import numpy as np
from PIL import Image

class TBLogger:
    def __init__(self, logdir='runs/default'):
        os.makedirs(logdir, exist_ok=True)
        self.writer = SummaryWriter(logdir)

    def add_scalar(self, name, value, step):
        self.writer.add_scalar(name, value, step)

    def add_image(self, name, np_image, step):
        # Accepts HxW or HxWx3 arrays in [0,1] or [0,255]
        img = np.asarray(np_image)
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        # (H,W,C) -> (C,H,W)
        img = img.transpose(2,0,1)
        self.writer.add_image(name, img, step)

    def add_video(self, name, frames, step, fps=10):
        # frames: list/array of HxWx3 uint8
        fr = np.array(frames)
        if fr.dtype != np.uint8:
            fr = (fr * 255).astype(np.uint8)
        # (T,H,W,C) -> (1,C,T,H,W)
        if fr.ndim == 3:
            fr = fr[None]
        fr = fr.transpose(0,3,1,2)
        # convert to (B,C,T,H,W)
        fr = fr[:, :, None, :, :]
        try:
            self.writer.add_video(name, fr, step, fps=fps)
        except Exception:
            # fallback: log first frame
            self.add_image(name + '/frame0', fr[0][:,0].transpose(1,2,0), step)

    def add_histogram(self, name, values, step):
        self.writer.add_histogram(name, values, step)

    def close(self):
        self.writer.close()
