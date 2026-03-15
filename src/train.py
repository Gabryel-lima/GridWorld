import argparse
import time
import numpy as np
import os
import sys
import warnings
import gc

# Suppress C++ warnings from PyTorch (NNPACK) permanently unless DEBUG_STDERR is set
if not os.environ.get('DEBUG_STDERR'):
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    try:
        # Redirect stderr (fd 2) to /dev/null permanently
        _devnull = os.open(os.devnull, os.O_RDWR)
        os.dup2(_devnull, 2)
        os.close(_devnull)
    except Exception:
        pass

import torch
import torch.optim as optim
warnings.filterwarnings('ignore', category=UserWarning, module='torch')
import gymnasium as gym
import minigrid
# Ensure project root is on sys.path when running the script directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.encoder import CNNEncoder
from src.models.forward_model import ForwardModel
from src.agents.a2c_agent import ActorCritic
from src.utils.logging import TBLogger
from src.utils.visualization import visits_to_heatmap, save_gif, save_mp4, overlay_text_on_frames
import os
import glob
import shutil

# optional W&B
try:
    import wandb
except Exception:
    wandb = None




def preprocess(obs):
    # obs from MiniGrid: dict with 'image' (H,W,C)
    img = obs['image']
    img = np.transpose(img, (2,0,1)).astype(np.float32) / 255.0
    return img


def onehot(actions, n_actions):
    # robust one-hot: accepts scalar or 1D tensor
    if actions.dim() == 0:
        actions = actions.unsqueeze(0)
    actions = actions.long().view(-1, 1)
    a = torch.zeros((actions.size(0), n_actions), dtype=torch.float32, device=actions.device)
    a.scatter_(1, actions, 1.0)
    return a


def train(args):
    device = torch.device('cpu')
    render_mode = 'rgb_array' if args.record_video else None
    env_kwargs = {'render_mode': render_mode}
    if render_mode and args.video_tile_size:
        env_kwargs['tile_size'] = args.video_tile_size
    env = gym.make(args.env, **env_kwargs)
    obs, _ = env.reset()
    n_actions = env.action_space.n

    encoder = CNNEncoder(in_channels=3, latent_dim=args.latent_dim).to(device)
    actor_critic = ActorCritic(args.latent_dim, n_actions).to(device)
    forward_model = ForwardModel(args.latent_dim, n_actions).to(device)

    optim_ac = optim.Adam(list(encoder.parameters()) + list(actor_critic.parameters()), lr=args.lr)
    optim_fm = optim.Adam(forward_model.parameters(), lr=args.lr)

    logger = TBLogger(logdir=args.logdir)
    # W&B init
    use_wandb = args.use_wandb and (wandb is not None)
    if args.use_wandb and wandb is None:
        print('Warning: wandb requested but not installed; continuing without wandb')
        use_wandb = False
    if use_wandb:
        wb_mode = 'online' if ('WANDB_API_KEY' in os.environ and os.environ.get('WANDB_API_KEY')) else 'offline'
        wandb.init(project=args.wandb_project, config=vars(args), mode=wb_mode)
        # optionally watch models for gradients/parameters
        try:
            wandb.watch(encoder, log='gradients', log_freq=100)
            wandb.watch(actor_critic, log='gradients', log_freq=100)
            wandb.watch(forward_model, log='gradients', log_freq=100)
        except Exception:
            pass

    # training buffers
    rollout = []
    total_steps = 0
    start_time = time.time()
    visit_counts = {}
    all_frames = [] if args.record_video else None
    if args.record_video:
        os.makedirs(os.path.join(args.logdir, 'videos'), exist_ok=True)

    # get initial latent
    obs_t = preprocess(obs)
    obs_t = torch.tensor(obs_t).unsqueeze(0).to(device)

    # Add memory monitoring
    if args.monitor_memory:
        print("Monitoring memory usage during training...")

    for update in range(args.updates):
        # keep per-update frames only (avoid accumulating frames across updates,
        # which would grow unbounded and can cause long stalls when processing)
        frames = []
        # collect rollout
        for step in range(args.rollout_len):
            with torch.no_grad():
                z_t = encoder(obs_t)
                action, logp, value = actor_critic.get_action(z_t)
            a = int(action.item())
            obs_next, _, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            obs_tp1 = preprocess(obs_next)
            obs_tp1 = torch.tensor(obs_tp1).unsqueeze(0).to(device)
            with torch.no_grad():
                z_tp1 = encoder(obs_tp1)
                a_onehot = onehot(action.unsqueeze(0), n_actions)
                pred = forward_model(z_t, a_onehot)
                intrinsic = torch.nn.functional.mse_loss(pred, z_tp1, reduction='none').mean(dim=-1)

            rollout.append({
                'obs': obs_t, 'action': action, 'logp': logp, 'value': value, 'intrinsic': intrinsic.item(), 'z_t': z_t, 'z_tp1': z_tp1
            })

            # record visitation (if environment exposes agent_pos)
            pos = None
            try:
                if hasattr(env, 'agent_pos'):
                    pos = tuple(env.agent_pos)
                elif hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'agent_pos'):
                    pos = tuple(env.unwrapped.agent_pos)
            except Exception:
                pos = None
            if pos is not None:
                visit_counts[pos] = visit_counts.get(pos, 0) + 1

            # optional video frames
            if args.record_video:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
                    if all_frames is not None:
                        all_frames.append(frame)

            obs_t = obs_tp1
            total_steps += 1
            if done:
                obs, _ = env.reset()
                obs_t = torch.tensor(preprocess(obs)).unsqueeze(0).to(device)


        # prepare batches
        intrinsic_rewards = np.array([r['intrinsic'] for r in rollout], dtype=np.float32)
        # normalize reward
        if intrinsic_rewards.std() > 1e-6:
            intrinsic_rewards = (intrinsic_rewards - intrinsic_rewards.mean()) / (intrinsic_rewards.std())

        returns = []
        R = 0
        for r in intrinsic_rewards[::-1]:
            R = r + args.gamma * R
            returns.insert(0, R)
        returns = torch.tensor(returns, dtype=torch.float32)

        # optimize forward model
        z_t_batch = torch.cat([r['z_t'] for r in rollout], dim=0)
        a_batch = torch.stack([r['action'] for r in rollout]).to(device)
        a_onehot = onehot(a_batch, n_actions)
        z_tp1_batch = torch.cat([r['z_tp1'] for r in rollout], dim=0)

        pred_batch = forward_model(z_t_batch, a_onehot)
        fm_loss = torch.nn.functional.mse_loss(pred_batch, z_tp1_batch)
        optim_fm.zero_grad(); fm_loss.backward(); optim_fm.step()

        # policy update (simplified A2C)
        logits_batch = []
        value_batch = []
        logp_batch = []
        action_batch = []
        for r in rollout:
            logits, value = actor_critic(r['z_t'])
            # use logits directly for numerical stability (avoid softmax -> probs validation)
            if not torch.all(torch.isfinite(logits)):
                logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(r['action'])
            logits_batch.append(logits)
            value_batch.append(value)
            logp_batch.append(logp)
            action_batch.append(r['action'])

        values = torch.stack(value_batch).squeeze(-1)
        logps = torch.stack(logp_batch)

        # Robust normalization: avoid NaNs when std is undefined (e.g., single-element arrays)
        if returns.numel() > 1:
            r_std = returns.std(unbiased=False)
            if torch.isfinite(r_std) and r_std.item() > 1e-8:
                returns = (returns - returns.mean()) / (r_std + 1e-8)
            else:
                returns = returns - returns.mean()
        else:
            # single element -> just zero-mean it
            returns = returns - returns.mean()
        advantages = returns - values.detach()

        policy_loss = -(logps * advantages).mean()
        value_loss = 0.5 * (returns - values).pow(2).mean()
        loss = policy_loss + args.vf_coef * value_loss

        optim_ac.zero_grad(); loss.backward(); optim_ac.step()

        # logging
        logger.add_scalar('loss/total', loss.item(), update)
        logger.add_scalar('loss/forward_mse', fm_loss.item(), update)
        logger.add_scalar('misc/steps', total_steps, update)
        # speed
        speed = total_steps / (time.time() - start_time + 1e-8)
        logger.add_scalar('speed/steps_per_sec', speed, update)

        # intrinsic reward stats
        mean_intrinsic = float(np.mean(intrinsic_rewards)) if len(intrinsic_rewards) > 0 else 0.0
        std_intrinsic = float(np.std(intrinsic_rewards)) if len(intrinsic_rewards) > 0 else 0.0
        logger.add_scalar('intrinsic/mean', mean_intrinsic, update)
        logger.add_scalar('intrinsic/std', std_intrinsic, update)

        # policy entropy
        entropies = []
        for r in rollout:
            logits, _ = actor_critic(r['z_t'])
            if not torch.all(torch.isfinite(logits)):
                logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
            dist = torch.distributions.Categorical(logits=logits)
            entropies.append(dist.entropy())
        if len(entropies) > 0:
            mean_entropy = torch.stack(entropies).mean().item()
            logger.add_scalar('policy/entropy', mean_entropy, update)
        else:
            mean_entropy = 0.0

        # action histogram
        try:
            a_np = torch.stack([r['action'] for r in rollout]).cpu().numpy()
            logger.add_histogram('actions', a_np, update)
        except Exception:
            a_np = None

        # also send to wandb if enabled
        if use_wandb:
            wandb.log({
                'loss/total': loss.item(),
                'loss/forward_mse': fm_loss.item(),
                'misc/steps': total_steps,
                'speed/steps_per_sec': speed,
                'intrinsic/mean': mean_intrinsic,
                'intrinsic/std': std_intrinsic,
                'policy/entropy': mean_entropy,
            }, step=update)
            if a_np is not None:
                try:
                    wandb.log({'actions/hist': wandb.Histogram(a_np)}, step=update)
                except Exception:
                    pass

        # coverage heatmap
        heat_img = visits_to_heatmap(visit_counts)
        logger.add_image('coverage/heatmap', heat_img, update)
        logger.add_scalar('coverage/unique_positions', len(visit_counts), update)

        # print concise terminal status for easy monitoring
        try:
            print(f"[update {update}] loss={loss.item():.4f} fm={fm_loss.item():.4f} steps={total_steps} speed={speed:.2f} mean_intrinsic={mean_intrinsic:.4f} unique_pos={len(visit_counts)}")
        except Exception:
            pass

        # When recording, keep collecting frames. We avoid saving per-update files
        # to prevent many small files; a single combined GIF/MP4 will be saved at the end.
        if args.record_video and len(frames) > 0 and (update % args.video_interval == 0):
            # Optionally add to tensorboard (no disk files)
            overlay_lines = [f"step: {total_steps}", f"mean_intrinsic: {mean_intrinsic:.4f}"]
            try:
                overlayed = overlay_text_on_frames(frames, overlay_lines)
            except Exception:
                overlayed = frames
            try:
                logger.add_video('run/video', overlayed, update, fps=args.video_fps)
            except Exception:
                try:
                    logger.add_image('run/first_frame', overlayed[0], update)
                except Exception:
                    pass
            # append to all_frames if collecting a single combined video
            if all_frames is not None:
                all_frames.extend(frames)
            # clear per-update frames
            frames = []

        rollout = []

        if update % args.save_interval == 0:
            torch.save({'encoder': encoder.state_dict(), 'ac': actor_critic.state_dict(), 'fm': forward_model.state_dict()}, f"checkpoint_{update}.pt")

    # After training, save a single combined GIF and optional MP4 for visualization
    if args.record_video and all_frames is not None and len(all_frames) > 0:
        overlay_lines = [f"total_steps: {total_steps}", f"mean_intrinsic: {mean_intrinsic:.4f}"]
        try:
            overlayed = overlay_text_on_frames(all_frames, overlay_lines)
        except Exception:
            overlayed = all_frames
        single_gif_path = os.path.join(args.logdir, 'videos', 'run_full.gif')
        save_gif(overlayed, single_gif_path, fps=args.video_fps)
        print('Saved combined gif to', single_gif_path)
        if args.save_mp4:
            single_mp4_path = os.path.join(args.logdir, 'videos', 'run_full.mp4')
            save_mp4(overlayed, single_mp4_path, fps=args.mp4_fps)
            print('Saved combined mp4 to', single_mp4_path)
            if use_wandb:
                try:
                    wandb.log({"run/full_mp4": wandb.Video(single_mp4_path, fps=args.mp4_fps, format='mp4')}, step=update)
                except Exception:
                    pass

    logger.close()


def cleanup_previous():
    print('Cleaning previous checkpoints, videos and logs...')
    # remove checkpoint files
    try:
        for f in glob.glob(os.path.join(os.getcwd(), 'checkpoint_*.pt')):
            try:
                os.remove(f)
            except Exception:
                pass
    except Exception:
        pass
    # remove eval videos and tensorboard runs
    shutil.rmtree('eval_videos', ignore_errors=True)
    shutil.rmtree('runs', ignore_errors=True)
    # remove wandb latest-run folder if present
    shutil.rmtree(os.path.join('wandb', 'latest-run'), ignore_errors=True)
    print('Cleanup done.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='MiniGrid-Empty-5x5-v0')
    parser.add_argument('--total_steps', type=int, default=5000)
    parser.add_argument('--rollout_len', type=int, default=20)
    parser.add_argument('--latent_dim', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--updates', type=int, default=50)
    parser.add_argument('--vf_coef', type=float, default=0.5)
    parser.add_argument('--logdir', type=str, default='runs/exp')
    parser.add_argument('--save_interval', type=int, default=250)
    parser.add_argument('--record_video', action='store_true', default=True, help='Record video during training (default: True)')
    parser.add_argument('--single_video', action='store_true', default=True, help='Collect all frames and save a single combined video at the end (default: True)')
    parser.add_argument('--video_tile_size', type=int, default=64, help='Tile size to pass to env.render to increase resolution')
    parser.add_argument('--video_interval', type=int, default=100)
    parser.add_argument('--video_fps', type=int, default=10)
    parser.add_argument('--save_mp4', action='store_true', default=True, help='Save MP4 videos (default: True)')
    parser.add_argument('--mp4_interval', type=int, default=100)
    parser.add_argument('--mp4_fps', type=int, default=15)
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default='grid-explore')
    parser.add_argument('--no-cleanup', action='store_true', help='Skip cleaning previous runs/checkpoints before training (default: cleanup enabled)')
    parser.add_argument('--monitor_memory', action='store_true', help='Monitor memory usage during training')
    args = parser.parse_args()

    # Cleanup previous saved artifacts by default (unless --no-cleanup is specified)
    if not args.no_cleanup:
        try:
            cleanup_previous()
        except Exception:
            pass

    if args.use_wandb and wandb is None:
        raise RuntimeError('wandb requested but not installed. pip install wandb')

    train(args)
