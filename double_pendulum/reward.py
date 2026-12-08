'''The acrobot swing-up reward, as a closed form of the observation.

This is the same arrangement the cart-pole arm uses (`parc_rl/reward_fns.py:cart_reward`)
and for the same reason: if the reward is an analytic function of the observation, the
surrogate never has to learn it, and the reward PPO is trained on inside the surrogate is
the identical expression the simulator pays out. Only the DYNAMICS are learned. A reward
model that had to be fitted would add a second source of error on top of the dynamics
error, and the two would be impossible to tell apart in a result.

The factored shape -- upright * small_control * small_velocity -- is copied from
`cart_reward` rather than invented, so the two swing-up tasks in this repo are scored the
same way and their numbers mean comparable things. The cart's `centered` factor has no
analogue here (the acrobot's pivot is fixed, so there is nothing to keep centred) and is
dropped; nothing else is changed.

WHY THE HEIGHT IS EXACT IN THE OBSERVATION
------------------------------------------
The observation carries the angles as (cos, sin) pairs, and the tip height needs
cos(q1 + q2), which the angle-sum identity recovers exactly:

    cos(q1 + q2) = cos q1 cos q2 - sin q1 sin q2

so no angle ever has to be reconstructed with arctan2, and the reward stays a polynomial
in the observation. That matters for the surrogate: arctan2 is discontinuous at the branch
cut, and a reward with a cliff in it is a reward a ridge readout's smooth state error can
cross without warning.

WHY NOT A BONUS FOR REACHING THE TOP
------------------------------------
A sparse "tip above a line" bonus is the usual Acrobot-v1 reward, and it is the wrong
choice inside a learned surrogate: PPO would be chasing a signal that only ever appears in
states the model is least able to predict, so most of the gradient would come from
hallucinated successes. The shaped height term pays out everywhere, including during the
energy pumping that the swing-up actually consists of.
'''
import numpy as np


def tolerance(x, bounds=(0.0, 0.0), margin=0.0, sigmoid='gaussian',
              value_at_margin=0.1):
    """`dm_control.utils.rewards.tolerance`, for the two cases this reward uses.

    Reimplemented rather than imported so the package needs only numpy and gymnasium.
    dm_control is a heavy dependency -- it pulls MuJoCo and labmaze -- and importing it
    for one shaping function would make an otherwise dependency-light environment
    impossible to install in a plain RL setup.

    It is a REIMPLEMENTATION, so it is pinned: `test_acrobot.py` compares it against the
    real dm_control over a grid whenever dm_control happens to be installed, and skips
    the comparison otherwise. The cart-pole arm in this repository is scored with the
    genuine article, and the two rewards have to mean the same thing.
    """
    lower, upper = bounds
    if lower > upper:
        raise ValueError('lower bound must not exceed upper bound')
    if margin < 0:
        raise ValueError('margin must be non-negative')

    x = np.asarray(x, dtype=float)
    in_bounds = np.logical_and(lower <= x, x <= upper)
    if margin == 0:
        value = np.where(in_bounds, 1.0, 0.0)
    else:
        d = np.where(x < lower, lower - x, x - upper) / margin
        value = np.where(in_bounds, 1.0, _sigmoid(d, value_at_margin, sigmoid))
    return float(value) if value.ndim == 0 else value


def _sigmoid(x, value_at_1, sigmoid):
    """1 at x == 0, decaying to `value_at_1` at x == 1."""
    if sigmoid == 'gaussian':
        if not 0 < value_at_1 < 1:
            raise ValueError('value_at_1 must be strictly between 0 and 1')
        scale = np.sqrt(-2 * np.log(value_at_1))
        return np.exp(-0.5 * (x * scale) ** 2)
    if sigmoid == 'quadratic':
        if not 0 <= value_at_1 < 1:
            raise ValueError('value_at_1 must be in [0, 1)')
        scale = np.sqrt(1 - value_at_1)
        scaled = x * scale
        return np.where(abs(scaled) < 1, 1 - scaled ** 2, 0.0)
    raise ValueError('unsupported sigmoid %r' % sigmoid)


def acrobot_reward(z, u, l1=1.0, l2=1.0, tau_max=1.0, vel_margin=8.0, ctrl_cost=1.0):
    '''Reward for one step, from the observation `z` and the applied torque `u`.

        z = [cos q1, sin q1, cos q2, sin q2, dq1, dq2]
        u = the action: one torque per ACTUATED joint (1 or 2 of them)

    Returns a value in [0, 1]: 0 hanging straight down, approaching 1 balanced at the top
    with the joints still and little torque being spent.

    `ctrl_cost` is the WEIGHT on the small-control factor, not a subtracted cost: 1.0 keeps
    cart_reward's factor exactly, 0.0 removes effort from the reward altogether.
    '''
    z = np.asarray(z, dtype=float).reshape(-1)
    cos1, sin1, cos2, sin2, dq1, dq2 = z[0], z[1], z[2], z[3], z[4], z[5]

    # tip height, normalised: -1 hanging, +1 inverted. Exact in the observation.
    cos12 = cos1 * cos2 - sin1 * sin2
    height = (-l1 * cos1 - l2 * cos12) / (l1 + l2)
    upright = (height + 1.0) / 2.0

    # effort, on the same (4 + x) / 5 scale as the cart's, so it can never zero the reward
    if ctrl_cost:
        uu = np.asarray(u, dtype=float).reshape(-1)
        scaled = uu / tau_max if tau_max else uu
        # The WORST (largest) torque sets the factor, so adding a second actuator cannot
        # make effort look cheaper by averaging: a policy that saturates one joint is
        # penalised the same whether or not the other happens to be idle.
        small_control = min(float(tolerance(v, margin=1, value_at_margin=0,
                                            sigmoid='quadratic')) for v in scaled)
        small_control = (4.0 + small_control) / 5.0
        small_control = 1.0 + ctrl_cost * (small_control - 1.0)
    else:
        small_control = 1.0

    # spin, on the cart's (1 + x) / 2 scale. Lenient by design: the swing-up REQUIRES high
    # joint rates during pumping, and a tight velocity penalty would forbid the only
    # trajectory that reaches the goal. It bites at the top, where catching the arm means
    # arriving slowly.
    slow = min(float(tolerance(dq1, margin=vel_margin)),
               float(tolerance(dq2, margin=vel_margin)))
    small_velocity = (1.0 + slow) / 2.0

    return float(upright * small_control * small_velocity)
