'''GIFs of the acrobot, for looking at the plant rather than measuring it.

Three things worth seeing, each its own `--mode`:

    chaos      two arms released from starts 1e-3 rad apart, unforced. They track each
               other for a second or so and then separate completely. This is the single
               most important fact about this plant, and it is why open-loop error of
               ANY learned model of it climbs to the no-better-than-the-mean level within
               about 1000 steps, however much data it was given. Nothing is learned here
               -- it is the SIMULATOR against ITSELF, so the divergence is the system's,
               not a model's.

    random     random torque from the hanging start -- the policy an off-policy buffer
               is typically filled with. The arm barely moves. This is finding 1 of
               calibrate.py made visible: the data this produces has never seen the arm
               above horizontal.

    wide       random torque from the `reset_mode: wide` distribution, for contrast.

    python double_pendulum/render.py                      # all three
    python double_pendulum/render.py --mode chaos --steps 1500

imageio, fps 20, every 5th frame. For the environment's own `render()`, which draws the
same arm through `draw_arm` below, see `env.py`.
'''
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from double_pendulum.acrobot import (ACROBOT_PROPERTIES, energy, rk4_step,  # noqa: E402
                                     tip_xy, unpack)
from double_pendulum.env import ACTUATION, DoublePendulumEnv   # noqa: E402

INK, MUTED, GRID = '#1f2937', '#6b7280', '#e5e7eb'
#: one colour per arm; the second only appears in `chaos`
ARM_A, ARM_B = '#2563eb', '#ea580c'


def _joints(q, l1, l2):
    '''Pivot, elbow and tip, in the drawing frame (+y up).'''
    ex, ey = l1 * np.sin(q[0]), -l1 * np.cos(q[0])
    tx, ty = tip_xy(q[0], q[1], l1, l2)
    return np.array([[0.0, 0.0], [ex, ey], [tx, ty]])


def setup_axes(ax, reach, horizon=True):
    '''The common frame: square, unlabelled, pivot marked.'''
    ax.clear()
    ax.set_xlim(-reach * 1.18, reach * 1.18)
    ax.set_ylim(-reach * 1.18, reach * 1.18)
    ax.set_aspect('equal')
    ax.axis('off')
    if horizon:
        # above this line the tip counts as "up", which is what the task is about
        ax.axhline(0.0, color=GRID, lw=1.2, zorder=0)
        ax.text(reach * 1.16, 0.04, 'horizon', fontsize=7.5, color=GRID,
                ha='right', va='bottom')
    ax.plot([0], [0], 'o', ms=7, color=MUTED, zorder=5)          # the fixed pivot


def draw_arm(ax, q, l1, l2, color=ARM_A, lw=4.0, alpha=1.0, zorder=3, trail=None,
             elbow_ms=6.0, tip_ms=9.0):
    '''Draw one arm at angles `q`.

    The single definition of what the arm looks like: `_frame` below uses it for the GIFs
    and `DoublePendulumEnv.render` uses it for `rgb_array`/`human`, so the environment's
    own rendering cannot drift away from the figures in the README.
    '''
    if trail is not None and len(trail) > 1:
        t = np.array(trail)
        ax.plot(t[:, 0], t[:, 1], '-', lw=1.2, color=color, alpha=.35, zorder=1)
    p = _joints(q, l1, l2)
    ax.plot(p[:, 0], p[:, 1], '-', lw=lw, color=color, zorder=zorder, alpha=alpha,
            solid_capstyle='round')
    ax.plot(p[1, 0], p[1, 1], 'o', ms=elbow_ms, color=color, zorder=zorder + 1)
    ax.plot(p[2, 0], p[2, 1], 'o', ms=tip_ms, color=color, zorder=zorder + 1,
            markeredgecolor='white', markeredgewidth=1.3)
    return p


def _frame(fig, ax, states, l1, l2, trails, title, subtitle, colors, hud=''):
    '''Draw one GIF frame and return it as an RGB array.'''
    setup_axes(ax, l1 + l2)

    # The second arm is drawn thinner and semi-transparent on top of the first, so that
    # while the two coincide BOTH are visible -- otherwise the later one hides the earlier
    # and the first seconds of `chaos`, where they agree, look like a single pendulum.
    n = len(states)
    for i, ((q, _qd), trail, c) in enumerate(zip(states, trails, colors)):
        lw, alpha = (4.0, 1.0) if (n == 1 or i == 0) else (2.0, 0.85)
        draw_arm(ax, q, l1, l2, color=c, lw=lw, alpha=alpha, zorder=3 + i, trail=trail,
                 elbow_ms=6 - 1.5 * i, tip_ms=9 - 2 * i)

    ax.set_title(title, fontsize=11, color=INK, fontweight='bold', loc='left', pad=36)
    # wrapped by hand: a single line overruns the frame and matplotlib will not wrap it
    for k, line in enumerate(subtitle):
        ax.text(0.0, 1.050 - k * 0.040, line, transform=ax.transAxes, fontsize=8.2,
                color=MUTED, ha='left', va='bottom')
    if hud:
        ax.text(0.5, -0.035, hud, transform=ax.transAxes, fontsize=8.6, color=MUTED,
                ha='center', va='top', family='monospace')

    fig.canvas.draw()
    # matplotlib >= 3.8 dropped tostring_rgb; buffer_rgba is present in both, so prefer it
    # and fall back only for the older canvases that lack it.
    if hasattr(fig.canvas, 'buffer_rgba'):
        return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    w, h = fig.canvas.get_width_height()
    return np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)


def rollout(mode, steps, dt=0.01, tau_max=1.0, seed=0, actuated='both',
            properties=ACROBOT_PROPERTIES):
    '''(list of per-arm (q, qd) sequences, title, subtitle, colors).'''
    _m1, _m2, l1, l2, _lc1, _lc2, _I1, _I2 = unpack(properties)
    rng = np.random.default_rng(seed)

    if mode == 'chaos':
        # Identical but for 1e-3 rad at the elbow, and NO torque on either.
        # E = 16.6 J, measured to be genuinely chaotic: a 1e-3 rad perturbation grows to
        # 2.39 rad in 12 s. A lower-energy start such as [2.0, 0.5] (E = 10 J) looks
        # similar but is near-regular -- it separates only to 0.06 rad -- and would
        # misrepresent the plant.
        a = (np.array([2.5, 0.5]), np.zeros(2))
        b = (np.array([2.5, 0.5 + 1e-3]), np.zeros(2))
        seqs = [[], []]
        for (q, qd), out in zip((a, b), seqs):
            q, qd = q.copy(), qd.copy()
            for _ in range(steps):
                out.append((q.copy(), qd.copy()))
                q, qd, _ = rk4_step(q, qd, 0.0, properties, dt)
        E = energy(*a, properties)
        return (seqs, 'Chaos: starts 0.001 rad apart, no torque',
                ('same simulator, same energy (%.1f J), nothing learned here --' % E,
                 'the divergence is the plant itself, not any model of it'),
                [ARM_A, ARM_B])

    env = DoublePendulumEnv({'tau_max': tau_max, 'max_episode_steps': steps,
                             'actuated': actuated,
                             'reset_mode': 'hanging' if mode == 'random' else 'wide'})
    env.reset(seed=seed)
    seq = []
    for _ in range(steps):
        seq.append((env.q.copy(), env.qdt.copy()))
        env.step(rng.uniform(-tau_max, tau_max, env.act_dim))
    n_act = len(ACTUATION[actuated])
    plural = '' if n_act == 1 else 's'
    if mode == 'random':
        return ([seq], 'Random torque, hanging start, %d actuator%s'
                % (n_act, plural),
                ('the policy an off-policy buffer is typically filled with:',
                 'the arm never once leaves the bottom of its swing'),
                [ARM_A])
    return ([seq], 'Random torque, wide reset, %d actuator%s'
            % (n_act, plural),
            ('what reset_mode: wide collects instead --',
             'every reset is a fresh pose, so the buffer spans the state space'),
            [ARM_A])


def make_gif(mode, out_path, steps=1200, every=5, fps=20, seed=0, dpi=70,
             actuated='both'):
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')                 # chosen here, not on import: see the top
    import matplotlib.pyplot as plt

    seqs, title, subtitle, colors = rollout(mode, steps, seed=seed, actuated=actuated)
    _m1, _m2, l1, l2, _lc1, _lc2, _I1, _I2 = unpack(ACROBOT_PROPERTIES)

    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=dpi)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.01, right=.99, top=.86, bottom=.06)
    frames, trails = [], [[] for _ in seqs]
    n = min(len(s) for s in seqs)
    for t in range(0, n, every):
        states = [s[t] for s in seqs]
        for trail, (q, _qd) in zip(trails, states):
            trail.append(tip_xy(q[0], q[1], l1, l2))
            if len(trail) > 60:              # a fading tail, not the whole history
                trail.pop(0)
        # the readout that makes the point numerically as well as visually: how far apart
        # the two arms are (chaos), or how high the tip has got (the other two)
        q0 = states[0][0]
        h0 = tip_xy(q0[0], q0[1], l1, l2)[1] / (l1 + l2)
        if len(states) > 1:
            q1_ = states[1][0]
            gap = float(np.abs((q0 - q1_ + np.pi) % (2 * np.pi) - np.pi).max())
            hud = 't = %5.2f s     separation = %.3f rad' % (t * 0.01, gap)
        else:
            hud = 't = %5.2f s     tip height = %+.2f  (+1 = inverted)' % (t * 0.01, h0)
        frames.append(_frame(fig, ax, states, l1, l2, trails, title, subtitle, colors, hud))
    plt.close(fig)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    imageio.mimsave(out_path, frames + [frames[-1]], fps=fps, loop=0)
    return out_path, len(frames)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', nargs='+', default=['chaos', 'random', 'wide'],
                    choices=['chaos', 'random', 'wide'])
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--actuated', default='both', choices=['both', 'elbow', 'shoulder'])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  'results'))
    a = ap.parse_args(argv)

    for mode in a.mode:
        path, n = make_gif(mode, os.path.join(a.out, 'acrobot_%s.gif' % mode),
                           steps=a.steps, every=a.every, fps=a.fps, seed=a.seed,
                           actuated=a.actuated)
        print('wrote %s  (%d frames, %.1f s of simulated time)'
              % (path, n, a.steps * 0.01))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
