"""Train / evaluate a reaching policy for robotic_arm_v1 with Stable-Baselines3.

    python train.py                                  # SAC, 100k steps -> runs/reach_sac.zip
    python train.py --algo ppo --steps 1e6 --n-envs 8
    python train.py --eval runs/reach_sac.zip        # success rate, headless
    python control.py --policy runs/reach_sac.zip    # watch it in the GUI
"""
import argparse
import os

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env

from arm_env import ArmEnv

ALGOS = {'sac': SAC, 'ppo': PPO}


def evaluate(model, episodes=50):
    env = ArmEnv()
    wins, dists = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            done = term or trunc
        wins.append(info['is_success'])
        dists.append(info['dist'])
    env.close()
    print(f'success {np.mean(wins):.0%} | final dist mean {np.mean(dists) * 100:.1f} cm over {episodes} episodes')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', choices=ALGOS, default='sac')
    ap.add_argument('--steps', type=float, default=100_000)
    ap.add_argument('--n-envs', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None, help='default: runs/reach_<algo>.zip')
    ap.add_argument('--eval', metavar='MODEL', help='only evaluate a saved model')
    ap.add_argument('--threads', type=int, default=4,
                    help='torch threads; all 16 cores made SAC ~50x slower than 4 on the dev laptop')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cls = ALGOS[args.algo]

    if args.eval:
        return evaluate(cls.load(args.eval))

    env = make_vec_env(ArmEnv, n_envs=args.n_envs, seed=args.seed)
    model = cls('MlpPolicy', env, seed=args.seed, verbose=1)  # logs rollout/success_rate
    model.learn(int(args.steps), log_interval=10 if args.algo == 'sac' else 1)
    out = args.out or f'runs/reach_{args.algo}.zip'
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    model.save(out)
    print('saved', out)
    evaluate(model)


if __name__ == '__main__':
    main()
