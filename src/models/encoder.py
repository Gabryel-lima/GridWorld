import torch
import torch.nn as nn

class CNNEncoder(nn.Module):
    """Encoder simples para observações do MiniGrid (imagens pequenas, ex: 7x7x3).
    Entrada esperada: numpy array (H,W,C) convertido para tensor (C,H,W) float32.
    """
    def __init__(self, in_channels=3, latent_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2,2)),
            nn.Flatten(),
        )
        # compute flatten size dynamically by forward with dummy
        flattened = 64 * 2 * 2
        self.fc = nn.Sequential(
            nn.Linear(flattened, latent_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (B, C, H, W)
        z = self.conv(x)
        z = self.fc(z)
        return z
