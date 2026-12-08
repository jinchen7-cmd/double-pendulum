'''`AcrobotEnv` -- underactuated double-pendulum swing-up as a Gymnasium environment.

Two links hang from a fixed pivot. A torque may be applied at the joint between them and
NONE at the pivot, so the controller cannot simply lift the arm: the torque available is
about a fifth of the gravitational torque at the elbow when the arm is horizontal, and the
swing-up consists of pumping energy in over several passes and then catching the arm at
the top. Posed here as an MDP so Ensemble PARC-RL can be pointed at it: PPO trains
entirely inside the learned reservoir surrogate, and only the surrogate ever sees a model
of the plant.

    observation (6)   [cos q1, sin q1, cos q2, sin q2, dq1, dq2]
    action (1)        elbow torque, clipped to +/- tau_max
    reward            upright * small_control * small_velocity   (reward.py)
    episode           max_episode_steps steps of dt, terminating early only on blow-up

Why the observation looks like that:

* Angles are carried as (cos, sin). The joints have no stops, so q wraps; a ridge readout
  fitted to a wrapping quantity would spend its capacity on the jump at +/-pi. The pairs
  are projected back onto the unit circle after every surrogate step by `project_acrobot`.
* The tip height is NOT in the observation, although it is what the reward pays for. It is
  an exact function of the four angle components (reward.py), so including it would add a
  fifth dependent channel for the surrogate to predict and to get inconsistent with the
  other four.

RESET DISTRIBUTION -- the one deliberate departure from the textbook task
-------------------------------------------------------------------------
The textbook acrobot starts hanging at rest. This environment defaults to `reset_mode:
wide`, which draws q1 and q2 uniformly from the whole circle, and that choice is forced by
how parc_rl collects data, not by taste.

parc_rl fills its off-policy buffer by driving the real plant with RANDOM torques. On this
plant that policy explores nothing: measured over 8000 collection steps from the hanging
start (`calibrate.py`), the normalised tip height stays inside [-1.00, -0.99] and |q1|
never exceeds 0.03*pi. Uncorrelated torque at 100 Hz does no net work on a pendulum -- it
averages out well below the resonance the swing-up has to excite. Temporally correlated
(Ornstein-Uhlenbeck) torque does better, reaching height -0.67, and still never once gets
the arm above horizontal. Even a 4x stronger elbow does not.

A surrogate fitted on that buffer has never seen the half of the state space the task is
about, so PPO trained inside it would be optimising a model that is pure extrapolation
exactly where the reward lives. Drawing resets from the whole circle puts 32% of collected
samples above the horizon and covers the full energy range.

This is "exploring starts" (Sutton & Barto), and it IS a change to the task: it hands the
learner states it would otherwise have to earn. It must therefore be reported, never
quietly assumed, and the swing-up proper -- from hanging, at rest -- is scored separately
with `reset_mode: hanging` by the report script. A number from the wide distribution is
not a swing-up result and should not be presented as one.

WHY THIS IS A HARDER TEST THAN THE CART-POLE
--------------------------------------------
The cart-pole swing-up is not chaotic; this is. Two nearby states diverge exponentially, so
open-loop surrogate error grows on a timescale set by the system itself rather than by the
model's accuracy, and the rollout length that remains honest is correspondingly short.
`model_horizon.py` measures where that limit falls before any training is committed, and
the surrogate rollout length in the configs is set from it -- not guessed.

Everything is configured through one dict, the way parc_rl's other environments are:

    AcrobotEnv({'tau_max': 1.0, 'max_episode_steps': 1000})
'''
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from double_pendulum.acrobot import (ACROBOT_PROPERTIES, GRAVITY, energy, rk4_step,
                                     tip_height, tip_xy, unpack, upright_energy, wrap)
from double_pendulum.reward import acrobot_reward

#: Which joint index each actuation mode drives. Index 0 is the SHOULDER (the fixed
#: pivot), index 1 the ELBOW (the joint between the links).
#:
#:   both      2 torques -- fully actuated. Not an acrobot: it can simply lift the arm.
#:   elbow     1 torque  -- the classic ACROBOT (Spong 1994), underactuated.
#:   shoulder  1 torque  -- the PENDUBOT, underactuated the other way.
ACTUATION = {'both': (0, 1), 'elbow': (1,), 'shoulder': (0,)}

#: Defaults; every one is overridable through the env config.
DEFAULTS = {
    'dt': 0.01,                   # integrator step
    'actuated': 'both',           # 'both' | 'elbow' | 'shoulder' -- which joints take a
                                  # torque, and therefore the action dimension. See
                                  # ACTUATION below.
    'tau_max': 1.0,               # torque limit per actuated joint, N m. Gravity alone
                                  # exerts 4.9 N m at the elbow with the arm horizontal,
                                  # so tau_max = 1.0 is a weak actuator either way.
    'gravity': GRAVITY,
    'vel_margin': 8.0,            # rad/s at which the reward's velocity factor has decayed
    'ctrl_cost': 1.0,             # weight on the small-control factor (0 = ignore effort)
    'max_episode_steps': 1000,    # 10 s at dt = 0.01
    'reset_mode': 'wide',         # 'wide' | 'hanging' -- see RESET DISTRIBUTION below
    'wide_qdt': 2.0,              # 'wide': joint velocities drawn from U(-wide_qdt, +wide_qdt)
    'hanging_frac': 0.25,         # 'wide': share of resets that are the true hanging start
    'q_noise': 0.05,              # reset spread of the joint angles, rad (hanging starts)
    'qdt_noise': 0.05,            # reset spread of the joint velocities, rad/s
    'qdt_limit': 50.0,            # terminate past this: the arm has run away
    'properties': None,           # link parameters; None = the standard acrobot
}


class DoublePendulumEnv(gym.Env):
    '''Planar double pendulum under gravity, with a configurable set of actuated joints.'''

    metadata = {'render_modes': []}

    def __init__(self, env_config=None):
        c = dict(DEFAULTS)
        c.update(env_config or {})
        # parc_rl copies extra bookkeeping into real_env_config; ignore anything unknown
        # rather than refusing to build, but keep the resolved config for the record.
        self.config = c

        self.properties = (ACROBOT_PROPERTIES if c['properties'] is None
                           else np.asarray(c['properties'], dtype=float))
        _, _, self.l1, self.l2, _, _, _, _ = unpack(self.properties)
        self.dt = float(c['dt'])
        self.actuated = str(c['actuated'])
        if self.actuated not in ACTUATION:
            raise ValueError("actuated must be one of %s, got %r"
                             % (sorted(ACTUATION), self.actuated))
        self.act_dim = len(ACTUATION[self.actuated])
        self.tau_max = float(c['tau_max'])
        self.gravity = float(c['gravity'])
        self.max_episode_steps = int(c['max_episode_steps'])
        self.reset_mode = str(c['reset_mode'])
        if self.reset_mode not in ('wide', 'hanging'):
            raise ValueError("reset_mode must be 'wide' or 'hanging', got %r" % self.reset_mode)
        self.wide_qdt = float(c['wide_qdt'])
        self.hanging_frac = float(c['hanging_frac'])
        self.q_noise = float(c['q_noise'])
        self.qdt_noise = float(c['qdt_noise'])
        self.qdt_limit = float(c['qdt_limit'])

        # The kwargs the reward is evaluated with. A config MUST give the reward model the
        # same ones; `reward_kwargs()` exists so the launcher can check that rather than
        # leaving the surrogate paying a different reward from the simulator.
        self._rew_kwargs = {'l1': float(self.l1), 'l2': float(self.l2),
                            'tau_max': self.tau_max,
                            'vel_margin': float(c['vel_margin']),
                            'ctrl_cost': float(c['ctrl_cost'])}

        obs_high = np.array([1.0, 1.0, 1.0, 1.0, self.qdt_limit, self.qdt_limit],
                            dtype=np.float64)
        self.observation_space = spaces.Box(-obs_high, obs_high, dtype=np.float64)
        self.action_space = spaces.Box(-self.tau_max, self.tau_max,
                                       shape=(self.act_dim,), dtype=np.float64)

        self.q = np.zeros(2)
        self.qdt = np.zeros(2)
        self.n_episode_steps = 0

    # ---- the MDP ---------------------------------------------------------------------
    def reward_kwargs(self):
        '''Exactly what the reward model must be configured with to match this env.'''
        return dict(self._rew_kwargs)

    def _obs(self):
        return np.array([np.cos(self.q[0]), np.sin(self.q[0]),
                         np.cos(self.q[1]), np.sin(self.q[1]),
                         self.qdt[0], self.qdt[1]], dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.n_episode_steps = 0
        if self.reset_mode == 'hanging':
            # The textbook start: hanging at rest, barely perturbed. This is the swing-up
            # proper, and it is what the reported result must be scored from.
            self.q = wrap(rng.normal(0.0, self.q_noise, 2))
            self.qdt = rng.normal(0.0, self.qdt_noise, 2)
        elif rng.random() < self.hanging_frac:
            # A quarter of wide resets ARE the true start. Angles uniform over the circle
            # crossed with uniform velocities almost never lands near hanging-at-rest
            # (E = -19.6 needs both near zero), and that is the one state every real
            # episode begins in -- the measured share of samples below E = -17 goes from
            # 0.015 to 0.26 by mixing it in. See calibrate.py.
            self.q = wrap(rng.normal(0.0, self.q_noise, 2))
            self.qdt = rng.normal(0.0, self.q_noise, 2)
        else:
            # Exploring starts. Angles over the whole circle; velocities uniform on a range
            # chosen by measurement, not guess: U(-2, 2) keeps 93% of draws inside the
            # energy band the task lives in (hanging-at-rest to upright-at-rest) while a
            # wider spread wastes most of the buffer on fast spinning the task never does,
            # and all of it stays far short of qdt_limit, so a reset never lands in a state
            # the episode would immediately terminate from.
            self.q = rng.uniform(-np.pi, np.pi, 2)
            self.qdt = rng.uniform(-self.wide_qdt, self.wide_qdt, 2)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(-1),
                    -self.tau_max, self.tau_max)
        if a.size != self.act_dim:
            raise ValueError('action has %d entries, this env is actuated %r (%d)'
                             % (a.size, self.actuated, self.act_dim))
        # scatter the action into (tau_shoulder, tau_elbow); unactuated joints stay at 0
        tau = np.zeros(2)
        tau[list(ACTUATION[self.actuated])] = a
        self.q, self.qdt, q2dt = rk4_step(self.q, self.qdt, tau, self.properties,
                                          self.dt, self.gravity)
        self.n_episode_steps += 1

        obs = self._obs()
        reward = acrobot_reward(obs, a, **self._rew_kwargs)

        terminated = bool(np.any(np.abs(self.qdt) > self.qdt_limit) or
                          not np.all(np.isfinite(obs)))
        truncated = bool(self.n_episode_steps >= self.max_episode_steps)

        x, y = tip_xy(self.q[0], self.q[1], self.l1, self.l2)
        info = {'x': float(x), 'y': float(y),
                'tau_shoulder': float(tau[0]), 'tau_elbow': float(tau[1]),
                'height': float(y),
                'height_norm': float(y / (self.l1 + self.l2)),
                'energy': energy(self.q, self.qdt, self.properties, self.gravity),
                'energy_target': upright_energy(self.properties, self.gravity),
                'tau': tau.copy(), 'q2dt': np.asarray(q2dt).copy()}
        return obs, float(reward), terminated, truncated, info

    # ---- helpers ---------------------------------------------------------------------
    def set_state(self, q, qdt):
        '''Place the arm exactly (used by the tests and by the report).'''
        self.q = wrap(np.asarray(q, dtype=float))
        self.qdt = np.asarray(qdt, dtype=float).copy()
        return self._obs()

    @staticmethod
    def state_from_obs(z):
        '''(q, qdt) back out of an observation -- the inverse of `_obs`.'''
        z = np.asarray(z, dtype=float)
        q = np.array([np.arctan2(z[1], z[0]), np.arctan2(z[3], z[2])])
        return q, z[4:6].copy()

    def tip_height(self):
        return float(tip_height(self.q[0], self.q[1], self.l1, self.l2))

    def __repr__(self):
        return ('DoublePendulumEnv(actuated=%r, act_dim=%d, tau_max=%g, dt=%g, g=%g, steps=%d)'
                % (self.actuated, self.act_dim, self.tau_max, self.dt, self.gravity,
                   self.max_episode_steps))


#: The underactuated special case keeps its own name: `actuated: 'elbow'` IS the acrobot,
#: existing configs name this class, and parc_rl resolves the env by attribute name.
#: Same class -- the actuation is a config key, not a subclass.
AcrobotEnv = DoublePendulumEnv
