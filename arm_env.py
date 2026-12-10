"""PyBullet digital twin of robotic_arm_v1 in a GenSim/cliport-style scene, with two Gymnasium tasks.

ArmEnv       reach a random point. Action: normalized joint velocities J1..J5 in [-1, 1]
             (scaled by each joint's URDF velocity limit). Reward: -distance.
PickPlaceEnv pick the ball, drop it in the basket. Action: Cartesian tcp step (x, y, z in units of SPEED)
             + gripper (>0 closes); IK keeps the gripper pointing down (GenSim also acts in Cartesian space).
             Has a scripted expert, `oracle()` (cf. GenSim Task.oracle), for demos / imitation learning.

    python arm_env.py   # self-check
"""
import os
import time

import gymnasium as gym
import numpy as np
import pybullet as p
from pybullet_utils.bullet_client import BulletClient

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, 'v1_robot', 'robotic_arm_v1_sim.urdf')
ARM = ['J1_base_yaw', 'J2_shoulder', 'J3_elbow', 'J4_wrist_pitch', 'J5_wrist_roll']
FINGERS = ['Finger_R_slide', 'Finger_L_slide']  # 0 = open, -0.04 = closed
HOME = np.array([0.0, 1.2, -1.5, -1.27, 0.0])   # gripper pointing down, tcp ~0.6 m in front
SIM_HZ, CTRL_HZ = 240, 10
# Goals = FK of random configs in this box (always reachable); front half-space only.
GOAL_Q_LOW = np.array([-1.5, 0.3, -2.2, -1.5, 0.0])
GOAL_Q_HIGH = np.array([1.5, 1.8, 0.3, 1.5, 0.0])

# GenSim/cliport look: plain light background, invisible ground, dark-grey workspace, its color palette.
BACKGROUND = (0.93, 0.93, 0.93)
TABLE_CENTER, TABLE_HALF = (0.52, 0.0), (0.33, 0.55)
COLORS = {  # cliport.utils.utils.COLORS
    'blue': (78, 121, 167), 'red': (255, 87, 89), 'green': (89, 169, 78), 'orange': (242, 142, 43),
    'yellow': (237, 201, 72), 'purple': (176, 122, 161), 'pink': (255, 157, 167), 'cyan': (118, 183, 178)}
BROWN = (156 / 255, 117 / 255, 95 / 255, 1)
# Recording camera: behind the base on the -y side, facing the inner "Hitachi Digital" label on the Upper_arm.
# From here the text rises along the arm (shoulder -> elbow, bottom-left -> top-right) and the forearm never
# covers it over the whole +-0.6 rad workspace; table and basket stay in view.
CAM_EYE, CAM_TARGET, CAM_FOVY = (-0.1, -1.0, 0.65), (0.3, 0.0, 0.27), 50.0


class ArmEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': CTRL_HZ}

    def __init__(self, render_mode=None, max_steps=100, success_dist=0.03):
        if not os.path.exists(URDF):
            import make_robot
            make_robot.build()
        self.render_mode, self.max_steps, self.success_dist = render_mode, max_steps, success_dist

        bg = ' '.join(f'--background_color_{c}={v}' for c, v in zip(('red', 'green', 'blue'), BACKGROUND))
        self.pb = pb = BulletClient(p.GUI, options=bg) if render_mode == 'human' else BulletClient(p.DIRECT)
        pb.setGravity(0, 0, -9.81)
        pb.setTimeStep(1 / SIM_HZ)
        if render_mode == 'human':  # same GUI setup as GenSim's Environment
            pb.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            pb.resetDebugVisualizerCamera(1.15, -22, -19, CAM_TARGET)  # same view as the recording camera
        elif render_mode == 'rgb_array':  # GPU OpenGL offscreen, as GenSim renders; must load before bodies
            import pkgutil
            egl = pkgutil.get_loader('eglRenderer')
            if egl:  # ponytail: no EGL -> getCameraImage silently falls back to TinyRenderer
                pb.loadPlugin(egl.get_filename(), '_eglRendererPlugin')

        # GenSim scene: big ground box (their plane.urdf) in the backdrop colour + visual-only dark workspace.
        # (A GEOM_PLANE ground segfaults the EGL renderer.)
        size = [50, 50, 5]
        ground = pb.createMultiBody(0, pb.createCollisionShape(p.GEOM_BOX, halfExtents=size),
                                    pb.createVisualShape(p.GEOM_BOX, halfExtents=size, rgbaColor=[*BACKGROUND, 1],
                                                         specularColor=[0, 0, 0], visualFramePosition=[0, 0, -0.005]),
                                    [0, 0, -size[2]])  # visual sunk 5 mm below the table: no z-fighting
        pb.changeDynamics(ground, -1, lateralFriction=1.0)
        table = pb.createVisualShape(p.GEOM_BOX, halfExtents=[*TABLE_HALF, 0.0005], rgbaColor=[0.2, 0.2, 0.2, 1])
        pb.createMultiBody(0, -1, table, basePosition=[*TABLE_CENTER, 0.0005])

        self.robot = pb.loadURDF(URDF, useFixedBase=True,
                                 flags=p.URDF_USE_INERTIA_FROM_FILE | p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES)
        info = [pb.getJointInfo(self.robot, j) for j in range(pb.getNumJoints(self.robot))]
        self.joint = {i[1].decode(): i[0] for i in info}
        self.tcp = {i[12].decode(): i[0] for i in info}['tcp']
        self.arm = [self.joint[n] for n in ARM]
        self.fingers = [self.joint[n] for n in FINGERS]
        self.lo, self.hi, self.effort, self.vmax = (np.array([info[j][k] for j in self.arm]) for k in (8, 9, 10, 11))
        self.set_q([0, 0, 0, -np.pi / 2, 0])  # straight arm, wrist pitched down -> tcp z axis = world -z
        self.down = pb.getLinkState(self.robot, self.tcp)[5]

        vis = pb.createVisualShape(p.GEOM_SPHERE, radius=0.02, rgbaColor=[1, 0.1, 0.1, 0.8])
        self.marker = pb.createMultiBody(baseVisualShapeIndex=vis, basePosition=[0, 0, -1])

        obs_dim = 5 + 5 + 3 + 3 + 3
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (5,), np.float32)
        self.q_cmd, self.goal, self.t = HOME.copy(), np.zeros(3), 0

    # --- robot API (also used by control.py) ---
    def set_q(self, q):
        """Teleport the arm (no physics)."""
        for j, qi in zip(self.arm, q):
            self.pb.resetJointState(self.robot, j, qi)

    def command(self, q, grip=0.0):
        """Joint position targets (rad), executed at URDF effort/velocity limits. grip: 0 open .. 1 closed."""
        for j, qi, f, v in zip(self.arm, q, self.effort, self.vmax):
            self.pb.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, qi, force=f, maxVelocity=v)
        for j in self.fingers:
            self.pb.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, -0.04 * grip, force=20, maxVelocity=0.02)

    def joint_state(self):
        s = self.pb.getJointStates(self.robot, self.arm)
        return np.array([x[0] for x in s]), np.array([x[1] for x in s])

    def tcp_pos(self):
        return np.array(self.pb.getLinkState(self.robot, self.tcp, computeForwardKinematics=True)[4])

    def ik(self, xyz, down=False):
        """IK for the tcp, biased toward HOME. down=True also keeps the gripper pointing straight down."""
        lo, hi = list(self.lo) + [-0.04, -0.04], list(self.hi) + [0, 0]  # 7 DOF: arm + fingers
        kw = dict(lowerLimits=lo, upperLimits=hi, jointRanges=list(np.subtract(hi, lo)),
                  restPoses=list(HOME) + [0, 0], maxNumIterations=100)
        if down:  # J1 sets the arm's azimuth; J5 absorbs any yaw mismatch
            yaw = p.getQuaternionFromEuler([0, 0, np.arctan2(xyz[1], xyz[0])])
            kw['targetOrientation'] = p.multiplyTransforms([0, 0, 0], yaw, [0, 0, 0], self.down)[1]
        return np.array(self.pb.calculateInverseKinematics(self.robot, self.tcp, xyz, **kw)[:5])

    def show_marker(self, xyz):
        self.pb.resetBasePositionAndOrientation(self.marker, xyz, [0, 0, 0, 1])

    def _apply(self, joint_action, grip=0.0):
        """Integrate normalized joint velocities into position targets and simulate one control step."""
        self.q_cmd = np.clip(self.q_cmd + np.clip(joint_action, -1, 1) * self.vmax / CTRL_HZ, self.lo, self.hi)
        self.command(self.q_cmd, grip)
        for _ in range(SIM_HZ // CTRL_HZ):
            self.pb.stepSimulation()
        if self.render_mode == 'human':
            time.sleep(1 / CTRL_HZ)
        self.t += 1

    def _home(self):
        self.set_q(HOME)
        for j in self.fingers:
            self.pb.resetJointState(self.robot, j, 0)
        self.q_cmd, self.t = HOME.copy(), 0
        self.command(HOME)

    # --- gym API ---
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        while True:  # sample a reachable goal: FK of a random config, above the floor, away from the base
            self.set_q(self.np_random.uniform(GOAL_Q_LOW, GOAL_Q_HIGH))
            self.goal = self.tcp_pos()
            if self.goal[2] > 0.05 and np.linalg.norm(self.goal[:2]) > 0.2:
                break
        self._home()
        self.show_marker(self.goal)
        return self._obs(), {}

    def step(self, action):
        self._apply(action)
        obs = self._obs()
        dist = float(np.linalg.norm(obs[-3:]))
        success = dist < self.success_dist
        return obs, -dist, success, self.t >= self.max_steps, {'is_success': success, 'dist': dist}

    def _obs(self):
        q, qd = self.joint_state()
        tcp = self.tcp_pos()
        return np.concatenate([q, qd, tcp, self.goal, self.goal - tcp]).astype(np.float32)

    def render(self, width=640, height=480):
        if self.render_mode != 'rgb_array':
            return None
        view = self.pb.computeViewMatrix(CAM_EYE, CAM_TARGET, [0, 0, 1])
        proj = self.pb.computeProjectionMatrixFOV(CAM_FOVY, width / height, 0.1, 10)
        _, _, rgb, _, seg = self.pb.getCameraImage(width, height, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)
        rgb = np.reshape(rgb, (height, width, 4))[:, :, :3].astype(np.uint8)
        rgb[np.reshape(seg, (height, width)) < 0] = np.uint8(np.multiply(BACKGROUND, 255))  # empty space -> backdrop
        return rgb

    def close(self):
        if self.pb is not None:
            self.pb.disconnect()
            self.pb = None


BALL_R = 0.025
BASKET_IN, BASKET_H, WALL = 0.16, 0.07, 0.01  # inner width, wall height, wall thickness (GenSim container)
SPAWN_R, SPAWN_YAW = (0.32, 0.72), 0.6        # objects spawn this far / this azimuth (rad) from the base
GRASP_DZ, CARRY_Z, SPEED = 0.005, 0.25, 0.015  # tcp above ball centre at grasp, carry height, m per step
GRIP_CONTACT = 0.45                            # finger closure (0..1) at which they squeeze a 5 cm ball


class PickPlaceEnv(ArmEnv):
    """Pick the ball, drop it in the basket. Sparse reward 1 on success."""

    def __init__(self, render_mode=None, max_steps=200):
        super().__init__(render_mode, max_steps)
        pb = self.pb
        self.ball = pb.createMultiBody(0.1, pb.createCollisionShape(p.GEOM_SPHERE, radius=BALL_R),
                                       pb.createVisualShape(p.GEOM_SPHERE, radius=BALL_R), [0, 0, -1])
        pb.changeDynamics(self.ball, -1, lateralFriction=1.0, rollingFriction=1e-4, spinningFriction=1e-3)
        for j in self.fingers:
            pb.changeDynamics(self.robot, j, lateralFriction=1.5)
        # Open-top box: floor + 4 walls (GenSim container-template, thicker walls). Static.
        w, h, t = BASKET_IN / 2, BASKET_H, WALL
        half = [[w + t, w + t, t / 2], [t / 2, w + t, h / 2], [t / 2, w + t, h / 2], [w, t / 2, h / 2], [w, t / 2, h / 2]]
        pos = [[0, 0, t / 2], [w + t / 2, 0, h / 2], [-w - t / 2, 0, h / 2], [0, w + t / 2, h / 2], [0, -w - t / 2, h / 2]]
        col = pb.createCollisionShapeArray([p.GEOM_BOX] * 5, halfExtents=half, collisionFramePositions=pos)
        vis = pb.createVisualShapeArray([p.GEOM_BOX] * 5, halfExtents=half, visualFramePositions=pos,
                                        rgbaColors=[BROWN] * 5)
        self.basket = pb.createMultiBody(0, col, vis, [0, 0, -1])
        self.basket_pos = np.zeros(3)

        obs_dim = 5 + 1 + 3 + 3 + 3 + 3 + 3
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

    def _spawn_xy(self):
        r, a = self.np_random.uniform(*SPAWN_R), self.np_random.uniform(-SPAWN_YAW, SPAWN_YAW)
        return np.array([r * np.cos(a), r * np.sin(a)])

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        ball_xy = self._spawn_xy()
        while True:  # cf. GenSim get_random_pose: random free spot in the workspace
            basket_xy = self._spawn_xy()
            if np.linalg.norm(basket_xy - ball_xy) > 0.25:
                break
        self.basket_pos = np.array([*basket_xy, 0])
        self.pb.resetBasePositionAndOrientation(self.basket, self.basket_pos, [0, 0, 0, 1])
        self.pb.resetBasePositionAndOrientation(self.ball, [*ball_xy, BALL_R], [0, 0, 0, 1])
        self.pb.resetBaseVelocity(self.ball, [0, 0, 0], [0, 0, 0])
        color = list(COLORS.values())[self.np_random.integers(len(COLORS))]
        self.pb.changeVisualShape(self.ball, -1, rgbaColor=[c / 255 for c in color] + [1])
        self._home()
        self.grip, self.phase = 0.0, 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(action, -1, 1)
        self.grip = float(a[3] > 0)
        q = self.ik(self.tcp_pos() + a[:3] * SPEED, down=True)
        self._apply((q - self.q_cmd) * CTRL_HZ / self.vmax, self.grip)  # joint speed limits still apply
        obs = self._obs()
        success = self.in_basket()
        return obs, float(success), success, self.t >= self.max_steps, {'is_success': success}

    def ball_pos(self):
        return np.array(self.pb.getBasePositionAndOrientation(self.ball)[0])

    def finger(self):
        return self.pb.getJointState(self.robot, self.fingers[0])[0] / -0.04  # 0 open .. 1 closed

    def in_basket(self):
        d = self.ball_pos() - self.basket_pos
        return bool(np.all(np.abs(d[:2]) < BASKET_IN / 2) and d[2] < BASKET_H)

    def _obs(self):
        q, _ = self.joint_state()
        tcp, ball = self.tcp_pos(), self.ball_pos()
        return np.concatenate([q, [self.finger()], tcp, ball, self.basket_pos, ball - tcp,
                               self.basket_pos - ball]).astype(np.float32)

    # --- scripted expert ---
    def _toward(self, target):
        """Cartesian action moving the tcp straight toward target, at most SPEED per step; and the distance."""
        d = (target - self.tcp_pos()) / SPEED
        n = np.linalg.norm(d)
        return d / max(n, 1.0), n * SPEED

    def oracle(self):
        """Perfect-case pick and place, as waypoints; closed loop on ball/tcp state. Returns the next action.
        Each waypoint counts as reached within one step (SPEED) of it, i.e. still at full speed: no slow
        final approach whose stopping point a cloned policy would have to hit exactly."""
        ball, grip = self.ball_pos(), -1.0
        if self.phase in (3, 4) and np.linalg.norm(ball - self.tcp_pos()) > 0.05:
            self.phase = 0  # ball not in the hand: re-grasp (cf. GenSim PickPlace check_grasp)
        if self.phase == 0:    # above the ball, gripper open
            a, d = self._toward(ball + [0, 0, 0.12])
            self.phase += d < SPEED
        elif self.phase == 1:  # straight down around it
            a, d = self._toward(ball + [0, 0, GRASP_DZ])
            self.phase += d < SPEED
        elif self.phase == 2:  # hold there and close until the fingers squeeze the ball (observable, unlike a timer)
            a, _ = self._toward(ball + [0, 0, GRASP_DZ])
            grip = 1.0
            self.phase += self.finger() >= GRIP_CONTACT
        elif self.phase == 3:  # lift
            a, d = self._toward(np.array([*ball[:2], CARRY_Z]))
            grip = 1.0
            self.phase += d < SPEED
        elif self.phase == 4:  # carry over the basket
            a, d = self._toward(self.basket_pos + [0, 0, CARRY_Z])
            grip = 1.0
            self.phase += d < SPEED
        else:                  # hold over the basket and open: the ball drops in
            a, _ = self._toward(self.basket_pos + [0, 0, CARRY_Z])
        return np.append(a, grip).astype(np.float32)


if __name__ == '__main__':
    from gymnasium.utils.env_checker import check_env

    env = ArmEnv()
    check_env(env.unwrapped, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert np.allclose(env.joint_state()[0], HOME, atol=1e-6)
    # Motors hold HOME against gravity.
    for _ in range(20):
        obs, *_ = env.step(np.zeros(5))
    assert np.abs(env.joint_state()[0] - HOME).max() < 0.02, env.joint_state()[0]
    # IK + motors reach a goal within tolerance -> goals are reachable and the tcp is right.
    env.q_cmd = env.ik(env.goal)
    for _ in range(80):
        obs, r, term, trunc, info = env.step(np.zeros(5))
    print(f'IK-driven dist to goal: {info["dist"]:.4f} m')
    assert info['dist'] < 0.03
    env.close()

    # The scripted expert solves pick-and-place.
    env = PickPlaceEnv()
    check_env(env.unwrapped, skip_render_check=True)
    wins = []
    for seed in range(10):
        env.reset(seed=seed)
        done = False
        while not done:
            *_, term, trunc, info = env.step(env.oracle())
            done = term or trunc
        wins.append(info['is_success'])
    print(f'oracle success {np.mean(wins):.0%}, last episode {env.t} steps')
    assert np.mean(wins) >= 0.9
    print('ok')
