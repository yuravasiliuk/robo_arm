"""Imitation learning for pick-and-place, GenSim/cliport-style:
  1) record scripted-oracle demos (like cliport/demos.py: only successful episodes are kept),
  2) behaviour cloning: regress the oracle's actions from state observations with an MLP,
  3) roll the policy out on unseen scenes (seeds offset by 10000, as cliport's test split).

    python train_il.py                            # 100 demos -> data/pick_place.npz, policy -> runs/pick_bc.pt
    python train_il.py --demos 300 --epochs 300
    python train_il.py --eval runs/pick_bc.pt     # success rate, headless
    python control.py --policy runs/pick_bc.pt    # watch it in the GUI
"""
import argparse
import os

import numpy as np
import torch
from torch import nn

from arm_env import PickPlaceEnv

TEST_SEED = 10_000


class BCPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, mean=None, std=None):
        super().__init__()
        self.register_buffer('mean', torch.zeros(obs_dim) if mean is None else torch.as_tensor(mean))
        self.register_buffer('std', torch.ones(obs_dim) if std is None else torch.as_tensor(std))
        self.net = nn.Sequential(nn.Linear(obs_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, act_dim), nn.Tanh())  # actions live in [-1, 1]

    def forward(self, obs):
        return self.net((obs - self.mean) / self.std)

    def predict(self, obs):
        with torch.no_grad():
            return self(torch.as_tensor(obs, dtype=torch.float32)).numpy()

    def save(self, path):
        torch.save({'obs_dim': len(self.mean), 'act_dim': self.net[-2].out_features,
                    'state_dict': self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path)
        policy = cls(ckpt['obs_dim'], ckpt['act_dim'])
        policy.load_state_dict(ckpt['state_dict'])
        return policy.eval()


def record(n):
    """Perfect-case oracle demos (clean; DART-style noise injection made the cloned policy worse here)."""
    env = PickPlaceEnv()
    obs_all, act_all, ep_all = [], [], []
    seed = 0
    while len(set(ep_all)) < n and seed < 3 * n:  # cf. demos.py max_eps
        obs, _ = env.reset(seed=seed)
        ep_obs, ep_act, done = [], [], False
        while not done:
            a = env.oracle()
            ep_obs.append(obs)
            ep_act.append(a)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        if info['is_success']:
            obs_all += ep_obs
            act_all += ep_act
            ep_all += [seed] * len(ep_obs)
        seed += 1
    env.close()
    print(f'recorded {len(set(ep_all))} demos ({seed} tried), {len(obs_all)} steps')
    return np.array(obs_all, np.float32), np.array(act_all, np.float32), np.array(ep_all)


def train(obs, act, epochs, batch=256):
    std = np.maximum(obs.std(0), 1e-3)  # constant features (basket z) stay at 0
    policy = BCPolicy(obs.shape[1], act.shape[1], obs.mean(0), std)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    X, Y = torch.as_tensor(obs), torch.as_tensor(act)
    for epoch in range(1, epochs + 1):
        perm, total = torch.randperm(len(X)), 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = ((policy(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if epoch % 25 == 0 or epoch == 1:
            print(f'epoch {epoch:4d}  mse {total / len(X):.5f}')
    return policy.eval()


def evaluate(policy, episodes=50):
    env = PickPlaceEnv()
    wins = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=TEST_SEED + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy.predict(obs))
            done = term or trunc
        wins.append(info['is_success'])
    env.close()
    print(f'BC success {np.mean(wins):.0%} over {episodes} unseen scenes')
    return np.mean(wins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--demos', type=int, default=100)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='runs/pick_bc.pt')
    ap.add_argument('--eval', metavar='MODEL', help='only evaluate a saved policy')
    ap.add_argument('--threads', type=int, default=4, help='torch threads (all cores is much slower here)')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    if args.eval:
        return evaluate(BCPolicy.load(args.eval))

    obs, act, ep = record(args.demos)
    os.makedirs('data', exist_ok=True)
    np.savez_compressed('data/pick_place.npz', obs=obs, act=act, episode=ep)
    policy = train(obs, act, args.epochs)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    policy.save(args.out)
    print('saved', args.out)
    evaluate(policy)


if __name__ == '__main__':
    main()
