'''MuJoCo-rendered GIFs of the double pendulum -- the look the cart-pole's swing_up.gif has.

The matplotlib renderer (`render.py`) stays: it is dependency-light and it can draw two
arms at once, which is what the chaos demo needs. This one is for when the picture is
meant to be looked at rather than read -- gradient sky, checkered ground, shaded links,
soft shadows -- using MuJoCo's builtin textures, the same ingredients dm_control's suite
uses for the cart-pole.

MUJOCO DRAWS; IT DOES NOT SIMULATE.
----------------------------------
Every pose shown here comes from `acrobot.py`'s RK4 integrator, the one checked by energy
conservation. This script sets `qpos` to those angles and calls `render`. MuJoCo never
integrates, and `model.xml` is never stepped. Running two simulators and showing one while
quoting the other is an easy way to publish a picture of something you did not measure, so
the model carries the plant's real parameters and `--self-check` asserts the angle mapping
against `tip_xy()` before any frame is drawn.

    python double_pendulum/render_mujoco.py                     # all modes
    python double_pendulum/render_mujoco.py --mode swing --width 720
    python double_pendulum/render_mujoco.py --self-check        # verify the mapping, exit

Modes:
    chaos    two runs 1e-3 rad apart, rendered as two GIFs side by side in one frame
    random   random torque from the hanging start -- it never leaves the bottom
    wide     random torque from the wide reset distribution
    swing    a PD controller using BOTH torques, which actually reaches the top; the only
             mode here that shows the task being done, and it is a hand-written
             controller, NOT a learned policy
'''
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from double_pendulum.acrobot import ACROBOT_PROPERTIES, energy, rk4_step, tip_xy, wrap  # noqa: E402
from double_pendulum.env import ACTUATION, DoublePendulumEnv  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, 'model.xml')


def load():
    import mujoco
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    return mujoco, model, data


def set_pose(mujoco, model, data, q):
    '''Put the rendered arm at the angles the integrator produced.'''
    data.qpos[0], data.qpos[1] = float(q[0]), float(q[1])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)       # kinematics only -- no integration


def self_check(verbose=True):
    '''The rendered arm must be at the pose acrobot.py says it is, not a mirror of it.'''
    mujoco, model, data = load()
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'tip')
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        q = rng.uniform(-np.pi, np.pi, 2)
        set_pose(mujoco, model, data, q)
        got = data.geom_xpos[tip_id]                 # MuJoCo's (x, y, z)
        want_x, want_y = tip_xy(q[0], q[1], 1.0, 1.0)
        worst = max(worst, abs(got[0] - want_x), abs(got[2] - want_y), abs(got[1]))
    if verbose:
        print('angle mapping OK: tip position matches tip_xy() to %.2e over 200 poses' % worst)
    assert worst < 1e-9, 'rendered pose disagrees with the plant by %.3e' % worst
    return worst


def trajectory(mode, steps, tau_max=1.0, seed=0, actuated='both',
               properties=ACROBOT_PROPERTIES):
    '''(list of q, caption) -- every pose from acrobot.py, never from MuJoCo.'''
    rng = np.random.default_rng(seed)

    if mode == 'chaos':
        out = []
        for eps in (0.0, 1e-3):
            q, qd = np.array([2.5, 0.5 + eps]), np.zeros(2)
            seq = []
            for _ in range(steps):
                seq.append(q.copy())
                q, qd, _ = rk4_step(q, qd, np.zeros(2), properties, 0.01)
            out.append(seq)
        return out, 'two starts 1e-3 rad apart, no torque'

    if mode == 'swing':
        # A PD to the upright using BOTH torques. Deliberately not a learned policy: it is
        # here to show the plant can be driven to the goal at all, which is the thing an
        # RL result has to beat.
        env = DoublePendulumEnv({'tau_max': 40.0, 'actuated': 'both',
                                 'reset_mode': 'hanging', 'max_episode_steps': steps})
        env.reset(seed=seed)
        env.set_state([0.0, 0.0], [0.0, 0.0])
        seq = []
        for _ in range(steps):
            seq.append(env.q.copy())
            err = wrap(np.array([np.pi, 0.0]) - env.q)
            env.step(np.clip(60.0 * err - 14.0 * env.qdt, -40.0, 40.0))
        return [seq], 'PD on both torques (hand-written, not learned)'

    env = DoublePendulumEnv({'tau_max': tau_max, 'actuated': actuated,
                             'max_episode_steps': steps,
                             'reset_mode': 'hanging' if mode == 'random' else 'wide'})
    env.reset(seed=seed)
    seq = []
    for _ in range(steps):
        seq.append(env.q.copy())
        env.step(rng.uniform(-tau_max, tau_max, env.act_dim))
    cap = ('random torque, hanging start' if mode == 'random'
           else 'random torque, wide reset distribution')
    return [seq], '%s, %d actuator%s' % (cap, env.act_dim,
                                         '' if env.act_dim == 1 else 's')


def make_gif(mode, out_path, steps=1200, every=5, fps=20, width=640, height=640,
             tau_max=1.0, seed=0, actuated='both'):
    import imageio.v2 as imageio
    import mujoco

    self_check(verbose=False)
    seqs, caption = trajectory(mode, steps, tau_max, seed, actuated)

    # one physics/data pair per arm, so `chaos` can show both at once
    _mj, model, _d = load()
    datas = [mujoco.MjData(model) for _ in seqs]
    renderer = mujoco.Renderer(model, height=height, width=width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    # Framed for the WHOLE reachable set, not for the pose that happens to be on screen:
    # the tip spans z = -2 to +2, so a tighter crop clips the arm exactly when it reaches
    # the goal -- the one moment the GIF exists to show.
    cam.lookat[:] = [0.0, 0.0, -0.35]
    cam.distance = 6.3
    cam.azimuth = 90.0           # look along -y, so the x-z plane of motion faces us
    cam.elevation = -5.0

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)

    frames = []
    n = min(len(s) for s in seqs)
    for t in range(0, n, every):
        tiles = []
        for seq, data in zip(seqs, datas):
            set_pose(mujoco, model, data, seq[t])
            renderer.update_scene(data, camera=cam, scene_option=opt)
            tiles.append(renderer.render())
        frames.append(np.hstack(tiles) if len(tiles) > 1 else tiles[0])
    if hasattr(renderer, 'close'):      # added in mujoco 3.x; 2.3.x frees on GC
        renderer.close()

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    imageio.mimsave(out_path, frames + [frames[-1]], fps=fps, loop=0)
    return out_path, len(frames), caption


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', nargs='+', default=['swing', 'chaos', 'random', 'wide'],
                    choices=['chaos', 'random', 'wide', 'swing'])
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=640)
    ap.add_argument('--tau-max', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--actuated', default='both', choices=['both', 'elbow', 'shoulder'])
    ap.add_argument('--self-check', action='store_true',
                    help='verify the render matches the plant, then exit')
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args(argv)

    if a.self_check:
        self_check()
        return 0

    self_check()
    for mode in a.mode:
        path, n, cap = make_gif(mode, os.path.join(a.out, 'dp_%s.gif' % mode),
                                steps=a.steps, every=a.every, fps=a.fps,
                                width=a.width, height=a.height, tau_max=a.tau_max,
                                seed=a.seed, actuated=a.actuated)
        print('wrote %s  (%d frames, %.1f s simulated)  -- %s'
              % (path, n, a.steps * 0.01, cap))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
