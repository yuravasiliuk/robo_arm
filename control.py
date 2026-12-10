"""Control and visualize robotic_arm_v1 in the PyBullet GUI (GenSim-style table scene).

    python control.py                                # joint sliders (J1..J5 + gripper), ball + basket on the table
    python control.py --ik                           # tcp x/y/z sliders, gripper kept pointing down
    python control.py --demo                         # scripted "perfect" pick-and-place, looping over random scenes
    python control.py --policy runs/pick_bc.pt       # watch the imitation-learned pick-and-place policy
    python control.py --policy runs/reach_sac.zip    # watch the RL reach policy (--algo ppo for PPO)
    python control.py --save_path gifs --num_records 6                        # headless: 6 oracle episodes -> GIFs
    python control.py --save_path gifs --num_records 6 --policy runs/pick_bc.pt  # same, learned policy
    python control.py --save_path gifs --num_records 6 --size 1280 960          # higher resolution

Mouse: ctrl+drag rotates, scroll zooms. Close the window to quit.
"""
import argparse
import os
import time

import pybullet as p
from PIL import Image

from arm_env import ARM, CTRL_HZ, HOME, SIM_HZ, ArmEnv, PickPlaceEnv


def teleop(env, ik):
    pb = env.pb
    pb.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)  # slider panel
    for flag in (p.COV_ENABLE_RGB_BUFFER_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                 p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
        pb.configureDebugVisualizer(flag, 0)
    if ik:
        sliders = [pb.addUserDebugParameter(n, lo, hi, v) for n, lo, hi, v in
                   zip('xyz', (-1, -1, 0), (1, 1, 1.2), env.tcp_pos())]
    else:
        sliders = [pb.addUserDebugParameter(n, lo, hi, v) for n, lo, hi, v in zip(ARM, env.lo, env.hi, HOME)]
    sliders.append(pb.addUserDebugParameter('gripper (0 open, 1 closed)', 0, 1, 0))

    while pb.isConnected():
        vals = [pb.readUserDebugParameter(s) for s in sliders]
        if ik:
            env.show_marker(vals[:3])
            q = env.ik(vals[:3], down=True)
        else:
            q = vals[:5]
        env.command(q, grip=vals[-1])
        pb.stepSimulation()
        time.sleep(1 / SIM_HZ)


def record(env, act, save_path, num_records, size):
    os.makedirs(save_path, exist_ok=True)
    for i in range(num_records):
        obs, _ = env.reset()
        frames, done = [env.render(*size)], False
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            frames.append(env.render(*size))
            done = term or trunc
        imgs = [Image.fromarray(f) for f in frames]
        path = os.path.join(save_path, f'episode_{i}.gif')
        hold = [1000 // CTRL_HZ] * (len(imgs) - 1) + [1500]  # real-time playback, 1.5 s pause on the last frame
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=hold, loop=0)
        print(f"{path} | {'success' if info['is_success'] else 'failed '} | {env.t} steps")


def play(env, act):
    while env.pb.isConnected():
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            done = term or trunc
        print(f"{'success' if info['is_success'] else 'failed '} | {env.t} steps")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ik', action='store_true', help='Cartesian tcp sliders instead of joint sliders')
    ap.add_argument('--demo', action='store_true', help='scripted pick-and-place oracle')
    ap.add_argument('--policy', help='trained policy: .pt (pick-and-place BC) or .zip (SB3 reach)')
    ap.add_argument('--algo', default='sac', choices=['sac', 'ppo'])
    ap.add_argument('--save_path', help='record episodes headless as GIFs into this folder (oracle unless --policy)')
    ap.add_argument('--num_records', type=int, default=6, help='number of episodes (GIFs) to record')
    ap.add_argument('--size', type=int, nargs=2, default=(640, 480), metavar=('W', 'H'), help='GIF resolution')
    args = ap.parse_args()
    mode = 'rgb_array' if args.save_path else 'human'
    args.demo |= bool(args.save_path)

    act = None
    if args.policy and args.policy.endswith('.zip'):
        from train import ALGOS  # SB3 only needed here
        model = ALGOS[args.algo].load(args.policy)
        env = ArmEnv(render_mode=mode)
        act = lambda obs: model.predict(obs, deterministic=True)[0]
    else:
        env = PickPlaceEnv(render_mode=mode)
        if args.policy:
            from train_il import BCPolicy
            act = BCPolicy.load(args.policy).predict
        elif args.demo:
            act = lambda obs: env.oracle()
    env.reset(seed=0)
    if args.save_path:
        record(env, act, args.save_path, args.num_records, args.size)
    else:
        try:
            play(env, act) if act else teleop(env, args.ik)
        except p.error:  # GUI window closed mid-step
            pass
