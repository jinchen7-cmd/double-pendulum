'''State postprocessing applied after every surrogate step.

The observation holds two unit vectors, (cos q1, sin q1) and (cos q2, sin q2). The ridge
readout predicts four independent numbers with no constraint tying each pair to the unit
circle, so over a rollout they drift off it and the angles they encode stop meaning
anything -- and because the reward reads the height straight out of those components, a
pair that has shrunk toward the origin quietly reports the arm as closer to horizontal
than it is. Renormalising after every step is the same trick `project_cartpole` plays for
the cart-pole's pole angle (parc_rl/dynamics_callbacks.py), applied twice instead of once.

The velocities are left alone: they are genuinely unbounded coordinates, and clipping them
here would hide exactly the blow-ups the screening step is meant to catch.

Registered into `parc_rl.dynamics_callbacks` so a config can name it:

    parc:
      callbacks: project_acrobot
'''
import numpy as np


def _unit(a, b):
    n = np.hypot(a, b)
    if n < 1e-12:            # degenerate prediction: fall back to angle 0 rather than NaN
        return 1.0, 0.0
    return a / n, b / n


def project_acrobot(z):
    '''Project both (cos, sin) pairs of the observation back onto the unit circle.'''
    z = np.asarray(z, dtype=float)
    c1, s1 = _unit(z[0], z[1])
    c2, s2 = _unit(z[2], z[3])
    return np.array([c1, s1, c2, s2, z[4], z[5]])
