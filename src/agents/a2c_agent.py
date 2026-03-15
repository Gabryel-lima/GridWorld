import torch
import torch.nn as nn
import torch.nn.functional as F

class ActorCritic(nn.Module):
    def __init__(self, latent_dim, n_actions, hidden=128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )
        self.critic = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, z):
        logits = self.actor(z)
        value = self.critic(z).squeeze(-1)
        return logits, value

    def get_action(self, z):
        logits, value = self.forward(z)
        # guard against NaN/inf in logits then use logits directly for numerical stability
        if not torch.all(torch.isfinite(logits)):
            logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp, value

    def get_action_greedy(self, z):
        logits, _ = self.forward(z)
        return torch.argmax(logits, dim=-1)
