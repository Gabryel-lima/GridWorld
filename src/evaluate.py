import argparse
import gymnasium as gym
import numpy as np
import torch
try:
    import minigrid.envs  # ensure MiniGrid envs are registered with Gym
except Exception:
    pass
import matplotlib.pyplot as plt
from src.models.encoder import CNNEncoder
from src.agents.a2c_agent import ActorCritic
from src.utils.visualization import save_gif, save_mp4, overlay_text_on_frames
import os
try:
    import wandb
except Exception:
    wandb = None


def preprocess(obs):
    img = obs['image']
    img = np.transpose(img, (2,0,1)).astype(np.float32) / 255.0
    return img


def evaluate(args):
    env = gym.make(args.env, render_mode='rgb_array', tile_size=args.video_tile_size)
    data = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    encoder = CNNEncoder(in_channels=3, latent_dim=args.latent_dim)
    ac = ActorCritic(args.latent_dim, env.action_space.n)
    encoder.load_state_dict(data['encoder'])
    ac.load_state_dict(data['ac'])

    visits = {}
    frames = []
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < args.max_steps:
            img = preprocess(obs)
            img = torch.tensor(img).unsqueeze(0)
            with torch.no_grad():
                z = encoder(img)
                action = ac.get_action_greedy(z).item()
            step_result = env.step(action)
            obs, _, terminated, truncated, _ = step_result
            done = terminated or truncated
            # record pos
            try:
                pos = tuple(env.agent_pos)
            except Exception:
                try:
                    pos = tuple(env.unwrapped.agent_pos)
                except Exception:
                    pos = None
            if pos is not None:
                visits[pos] = visits.get(pos, 0) + 1
            # frame
            f = env.render()
            if f is not None:
                frames.append(f)
            steps += 1

    # simple heatmap of visits
    if len(visits) == 0:
        print('No positions visited')
        return

    xs = [p[0] for p in visits.keys()]
    ys = [p[1] for p in visits.keys()]
    max_x = max(xs)+1
    max_y = max(ys)+1
    heat = np.zeros((max_x, max_y))
    for (x,y),v in visits.items():
        heat[x,y] = v
    plt.imshow(heat.T, origin='lower')
    plt.colorbar()
    plt.title('Visitation heatmap')
    # Save plot to file (headless environments) instead of showing interactively
    os.makedirs('eval_videos', exist_ok=True)
    path_heat = os.path.join('eval_videos', 'visits_heatmap.png')
    plt.savefig(path_heat, bbox_inches='tight')
    print('Saved heatmap to', path_heat)
    plt.close()

    if args.save_video and len(frames) > 0:
        os.makedirs('eval_videos', exist_ok=True)
        # overlay basic info
        lines = [f"env: {args.env}", f"episodes: {args.episodes}"]
        try:
            overlayed = overlay_text_on_frames(frames, lines)
        except Exception:
            overlayed = frames
        path_gif = os.path.join('eval_videos', 'eval_run.gif')
        save_gif(overlayed, path_gif, fps=10)
        print('Saved eval gif to', path_gif)
        path_mp4 = os.path.join('eval_videos', 'eval_run.mp4')
        save_mp4(overlayed, path_mp4, fps=15)
        print('Saved eval mp4 to', path_mp4)
        if args.use_wandb and wandb is not None:
            try:
                wandb.log({"eval/video": wandb.Video(path_mp4, fps=15, format='mp4')})
            except Exception:
                pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='MiniGrid-Empty-5x5-v0')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--max_steps', type=int, default=200)
    parser.add_argument('--latent_dim', type=int, default=128)
    parser.add_argument('--save_video', action='store_true')
    parser.add_argument('--video_tile_size', type=int, default=32, help='Tile size to pass to env.render to increase resolution')
    parser.add_argument('--use_wandb', action='store_true')
    args = parser.parse_args()
    if args.use_wandb and wandb is None:
        print('Warning: wandb not installed, continuing without W&B upload')
        args.use_wandb = False
    evaluate(args)
