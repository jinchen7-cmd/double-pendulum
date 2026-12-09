'''Planar pendulum chain under gravity, as a Gymnasium environment.

Which joints take a torque is a config key, so one implementation covers three classic
systems: the fully actuated arm (a torque at each joint), the ACROBOT of Spong (1994) and
Sutton & Barto (1998) with a torque at the elbow only, and the PENDUBOT with a torque at
the shoulder only. The task is to swing the tip above the pivot and hold it there.

    import gymnasium as gym
    import double_pendulum                      # this import registers the ids

    env = gym.make('DoublePendulum-v0')         # 2 torques, exploring starts
    env = gym.make('DoublePendulumSwingup-v0')  # 2 torques, textbook hanging start
    env = gym.make('Acrobot-continuous-v0')     # 1 torque at the elbow
    env = gym.make('Pendubot-continuous-v0')    # 1 torque at the shoulder

or directly, which is the form a config-driven trainer uses:

    from double_pendulum import DoublePendulumEnv
    env = DoublePendulumEnv({'tau_max': 1.0, 'actuated': 'elbow'})

THE CHAIN IS NOT LIMITED TO TWO LINKS. `NPendulumEnv` takes the number of links as a
parameter and is the same plant generalised -- at n = 2 it reproduces `DoublePendulumEnv`
step for step, which `test_nlink.py` pins:

    env = gym.make('NPendulum-v0', n_links=5)   # a five-link chain, every joint driven
    env = NPendulumEnv(n_links=5, actuated='tip')     # only the outermost joint
    env = NPendulumEnv(n_links=4, actuated=[0, 2])    # joints 0 and 2

Its step size defaults to `recommended_dt(n)`, because dt = 0.01 is a two-link choice and
a longer chain visibly leaks energy at it. See `nlink.py` and `npendulum.py`.

The plant is CHAOTIC: from q = (2.5, 0.5) a 0.001 rad perturbation grows to 2.39 rad in
12 s. Anything that rolls a learned model of it forward should measure how far that stays
honest rather than assume a horizon; `calibrate.py` measures what a random-torque policy
explores, which is the other thing worth knowing before training on it. See `env.py`.

Importing this package also installs the environment, its reward and its state projection
into parc_rl IF parc_rl is present (see `_register.py`); it is an optional dependency and
nothing in `parc_rl/` is modified.
'''
# Import order matters: each module imports the ones above it by submodule path, so the
# package being half-initialised while this runs is fine as long as nothing jumps ahead.
from double_pendulum.acrobot import (ACROBOT_PROPERTIES, GRAVITY, MAX_HEIGHT,  # noqa: F401
                                     as_torque_pair, energy, forward_dynamics,
                                     gravity_terms, rk4_step, tip_height, tip_xy,
                                     upright_energy, wrap)
from double_pendulum.callbacks import project_acrobot  # noqa: F401
from double_pendulum.reward import acrobot_reward  # noqa: F401
from double_pendulum.env import (ACTUATION, DEFAULTS, AcrobotEnv,  # noqa: F401
                                 DoublePendulumEnv)
from double_pendulum import nlink  # noqa: F401
from double_pendulum.npendulum import (NPENDULUM_DEFAULTS, NPendulumEnv,  # noqa: F401
                                        nlink_reward, recommended_dt, resolve_actuated)
from double_pendulum._register import (GYM_IDS, NPENDULUM_IDS,  # noqa: F401
                                        WorkerRegistrar, register, register_gym)

__all__ = ['DoublePendulumEnv', 'AcrobotEnv', 'ACTUATION', 'DEFAULTS', 'as_torque_pair', 'acrobot_reward', 'project_acrobot',
           'ACROBOT_PROPERTIES', 'GRAVITY', 'MAX_HEIGHT', 'forward_dynamics',
           'gravity_terms', 'rk4_step', 'wrap', 'tip_xy', 'tip_height',
           'energy', 'upright_energy', 'register', 'register_gym', 'GYM_IDS',
           'WorkerRegistrar', 'nlink', 'NPendulumEnv', 'NPENDULUM_DEFAULTS',
           'NPENDULUM_IDS', 'nlink_reward', 'recommended_dt', 'resolve_actuated']

#: Installed on import so that merely importing this package is enough, in any process.
#: Optional on purpose: parc_rl is how THIS repository trains on the environment, but the
#: environment itself is a plain Gymnasium env and must import without it, or the package
#: cannot be installed or distributed on its own.
try:
    REGISTERED = register()
except ImportError:
    REGISTERED = []

#: And the Gymnasium ids, so `gym.make('DoublePendulum-v0')` works for anyone who does not
#: care about parc_rl at all. Never fatal: a missing/odd gymnasium must not stop a training
#: run that would never have called gym.make in the first place.
try:
    GYM_REGISTERED = register_gym()
except Exception as _e:        # pragma: no cover
    GYM_REGISTERED = []
    import warnings as _w
    _w.warn('double_pendulum: gym ids not registered (%s)' % _e)
