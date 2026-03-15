import torch
import torch.nn as nn

class ForwardModel(nn.Module):
    """Prediz next latent a partir de (latent, action_onehot).
    """
    def __init__(self, latent_dim=128, n_actions=6, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_actions, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z, a_onehot):
        x = torch.cat([z, a_onehot], dim=-1)
        return self.net(x)
