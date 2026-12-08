'''Underactuated double-pendulum (acrobot) swing-up environment for Ensemble PARC-RL.

The classic benchmark of Spong (1994) and Sutton & Barto (1998): two links hanging from a
fixed pivot, a torque at the joint between them and none at the pivot, the task being to
swing the tip above the pivot. Posed as a Gymnasium environment so the RC-RL method in
this repository can be pointed at it.

It is the first CHAOTIC plant in this repo. The cart-pole swing-up and the two-link
tracking arm are both well behaved; here nearby states separate exponentially, which puts
a hard ceiling on how far a learned surrogate can be rolled out before PPO is optimising
fiction. That ceiling is measured by `model_horizon.py` and the configs are built from the
measurement.

Importing this package registers the environment, its reward and its state projection with
parc_rl (see `_register.py`); nothing in `parc_rl/` is modified.

    from double_pendulum import AcrobotEnv
    env = AcrobotEnv({'tau_max': 1.0})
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
from double_pendulum._register import (GYM_IDS, WorkerRegistrar, register,  # noqa: F401
                                        register_gym)

__all__ = ['DoublePendulumEnv', 'AcrobotEnv', 'ACTUATION', 'DEFAULTS', 'as_torque_pair', 'acrobot_reward', 'project_acrobot',
           'ACROBOT_PROPERTIES', 'GRAVITY', 'MAX_HEIGHT', 'forward_dynamics',
           'gravity_terms', 'rk4_step', 'wrap', 'tip_xy', 'tip_height',
           'energy', 'upright_energy', 'register', 'register_gym', 'GYM_IDS',
           'WorkerRegistrar']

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
