'''What the buffer-filling policy actually explores on this plant, measured.

parc_rl learns its surrogate from a buffer filled by driving the REAL plant with random
torques. Whether that buffer covers the states the task is about is a property of the
plant, not of the method, and on the acrobot the answer is no: uncorrelated torque at
100 Hz does essentially no net work on a pendulum, so the arm never leaves the bottom of
its swing. A surrogate fitted there is pure extrapolation everywhere the reward lives.

This script measures that rather than asserting it, and is the evidence behind
`reset_mode: wide` being the default in `env.py`. It also sizes the torque bound, the way
`tracking_arm/calibrate.py` does for the tracking arm.

    python double_pendulum/calibrate.py
    python double_pendulum/calibrate.py --steps 20000 --json out.json

Columns:
    height        normalised tip height, -1 hanging and +1 inverted
    energy        total mechanical energy; the swing-up must add E(up) - E(down)
    |q1|max       how far the first link ever swings, in units of pi
    above         fraction of collected samples with the tip above the pivot's horizon
'''
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from double_pendulum.acrobot import ACROBOT_PROPERTIES, energy, gravity_terms, unpack  # noqa: E402
from double_pendulum.env import DoublePendulumEnv  # noqa: E402


def collect(tau_max=1.0, reset_every=1000, steps=8000, reset_mode='hanging',
            corr=None, seed=0, actuated='both'):
    '''Drive the plant and report what was visited.

    `corr` None means independent torque each step, the policy parc_rl actually uses.
    A value in (0, 1) makes it Ornstein-Uhlenbeck with that correlation, which is the
    obvious thing to try when white noise fails to explore.
    '''
    env = DoublePendulumEnv({'tau_max': tau_max, 'max_episode_steps': reset_every,
                             'reset_mode': reset_mode, 'actuated': actuated})
    rng = np.random.default_rng(seed)
    H, E, Q1, term_count = [], [], [], 0
    nu = env.act_dim
    a = np.zeros(nu)
    for ep in range(max(1, steps // reset_every)):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        for _ in range(reset_every):
            if corr is None:
                a = rng.uniform(-tau_max, tau_max, nu)
            else:
                a = a * corr + rng.normal(0.0, tau_max * np.sqrt(1.0 - corr ** 2), nu)
                a = np.clip(a, -tau_max, tau_max)
            obs, _r, term, _trunc, info = env.step(a)
            H.append(info['height_norm'])
            E.append(info['energy'])
            Q1.append(np.arctan2(obs[1], obs[0]))
            if term:
                term_count += 1
                break
    H, E, Q1 = np.array(H), np.array(E), np.array(Q1)
    return {'height_min': float(H.min()), 'height_max': float(H.max()),
            'energy_min': float(E.min()), 'energy_max': float(E.max()),
            'q1_max_over_pi': float(np.abs(Q1).max() / np.pi),
            'frac_above_horizon': float((H > 0).mean()),
            'n_samples': int(H.size), 'terminations': term_count}


def torque_scale(properties=ACROBOT_PROPERTIES, g=9.8):
    '''The gravitational torque the elbow has to work against, for sizing tau_max.'''
    _m1, m2, _l1, _l2, _lc1, lc2, _I1, _I2 = unpack(properties)
    worst = g * m2 * lc2                       # arm horizontal: the largest gravity torque
    _G1, G2 = gravity_terms(np.pi / 2, 0.0, properties, g)
    return {'max_gravity_torque_at_elbow': float(worst), 'checked_against': float(G2),
            'energy_gap_down_to_up': float(
                energy(np.array([np.pi, 0.0]), np.zeros(2), properties, g)
                - energy(np.zeros(2), np.zeros(2), properties, g))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--steps', type=int, default=8000,
                    help='collection steps per row (default: the off-policy buffer size)')
    ap.add_argument('--tau-max', type=float, default=1.0)
    ap.add_argument('--actuated', default='both',
                    choices=['both', 'elbow', 'shoulder'])
    ap.add_argument('--json', default=None, help='also write the rows here')
    a = ap.parse_args(argv)

    scale = torque_scale()
    print('actuated: %s\n' % a.actuated)
    print('plant: gravity exerts %.2f N m at the elbow with the arm horizontal'
          % scale['max_gravity_torque_at_elbow'])
    print('       swing-up must add %.1f J of energy'
          % scale['energy_gap_down_to_up'])
    print('       tau_max = %.2f leaves the elbow %.1fx weaker than gravity alone\n'
          % (a.tau_max, scale['max_gravity_torque_at_elbow'] / a.tau_max))

    rows = [
        ('hanging start, random torque',      dict(reset_mode='hanging', corr=None)),
        ('hanging start, random, 2000/reset', dict(reset_mode='hanging', corr=None,
                                                   reset_every=2000)),
        ('hanging start, OU torque 0.99',     dict(reset_mode='hanging', corr=0.99)),
        ('hanging start, OU torque 0.995',    dict(reset_mode='hanging', corr=0.995)),
        ('WIDE start, random torque',         dict(reset_mode='wide', corr=None)),
        ('WIDE start, OU torque 0.99',        dict(reset_mode='wide', corr=0.99)),
    ]
    print('%-36s %15s %15s %9s %7s' % ('', 'height', 'energy', '|q1|max', 'above'))
    out = {'torque_scale': scale, 'tau_max': a.tau_max, 'steps': a.steps,
           'actuated': a.actuated, 'rows': {}}
    for label, kw in rows:
        r = collect(tau_max=a.tau_max, steps=a.steps, actuated=a.actuated, **kw)
        out['rows'][label] = r
        print('%-36s %6.2f..%+.2f %7.1f..%+.1f %8.2fpi %7.4f'
              % (label, r['height_min'], r['height_max'],
                 r['energy_min'], r['energy_max'],
                 r['q1_max_over_pi'], r['frac_above_horizon']))

    print('\nReading: from the hanging start no exploration policy tried here ever gets the')
    print('tip above the pivot, so a surrogate fitted on that buffer has never seen the')
    print('states the reward is paid in. That is why env.py defaults to reset_mode: wide.')

    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=2)
        print('wrote', a.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
