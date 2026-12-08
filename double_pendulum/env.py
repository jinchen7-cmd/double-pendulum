'''`DoublePendulumEnv` -- planar double pendulum under gravity, as a Gymnasium env.

Two links hang from a fixed pivot. WHICH JOINTS TAKE A TORQUE is a config key, so one
class is three classic systems:

    actuated='both'       a torque at each joint         fully actuated -- the DEFAULT
    actuated='elbow'      torque at the elbow only       the ACROBOT (Spong 1994)
    actuated='shoulder'   torque at the shoulder only    the PENDUBOT

    observation (6)   [cos q1, sin q1, cos q2, sin q2, dq1, dq2]
    action            one torque per actuated joint, clipped to +/- tau_max
    reward            upright * small_control * small_velocity, in [0, 1]  (reward.py)
    episode           max_episode_steps steps of dt, terminating early only on blow-up

q1 is measured from the DOWNWARD vertical and q2 relative to link 1, so (0, 0) is hanging
at rest and (pi, 0) is balanced upright.

The underactuated cases are the hard ones. At tau_max = 1.0 the available torque is about
a fifth of the gravitational torque at the elbow with the arm horizontal, so the
controller cannot simply lift the arm: the swing-up is pumping energy in over several
passes and then catching the arm at the top. `actuated='both'` can lift it directly, and
is the easier task on purpose -- it is the one with two control inputs.

Why the observation looks like that:

* Angles are carried as (cos, sin). The joints have no stops, so q wraps; a model fitted
  to a wrapping quantity would spend its capacity on the jump at +/-pi. The pairs are
  projected back onto the unit circle after every learned-model step by `project_acrobot`
  (callbacks.py).
* The tip height is NOT in the observation, although it is what the reward pays for. It is
  an exact function of the four angle components (reward.py), so including it would add a
  fifth dependent channel for a model to predict and to get inconsistent with the other
  four.

RESET DISTRIBUTION -- the one deliberate departure from the textbook task
-------------------------------------------------------------------------
The textbook start is hanging at rest. This environment defaults to `reset_mode: wide`,
which draws q1 and q2 uniformly from the whole circle, and that choice is forced by
measurement rather than taste.

Filling a buffer by driving the plant with RANDOM torques explores nothing here: measured
over 8000 steps from the hanging start (`calibrate.py`), the normalised tip height stays
inside [-1.00, -0.98] and |q1| never exceeds 0.04*pi. Uncorrelated torque at 100 Hz does
no net work on a pendulum -- it averages out well below the resonance the swing-up has to
excite. Temporally correlated (Ornstein-Uhlenbeck) torque does better, reaching height
-0.74, and still never once gets the arm above horizontal. Neither a second actuator nor
a 4x stronger one changes it.

A model fitted on that data has never seen the half of the state space the task is about,
so a policy trained inside it would be optimising pure extrapolation exactly where the
reward lives. Drawing resets from the whole circle puts 23% of collected samples above the
horizon and covers the full energy range. (Every figure in this paragraph is what
`calibrate.py` prints; run it rather than trusting this comment.)

This is "exploring starts" (Sutton & Barto), and it IS a change to the task: it hands the
learner states it would otherwise have to earn. It must therefore be reported, never
quietly assumed. The swing-up proper -- from hanging, at rest -- is `reset_mode: hanging`,
registered separately as `DoublePendulumSwingup-v0`. A number from the wide distribution
is not a swing-up result and should not be presented as one.

THIS PLANT IS CHAOTIC
---------------------
Two nearby states diverge exponentially: from q = (2.5, 0.5), a 0.001 rad perturbation
grows to 2.39 rad in 12 s. Open-loop error of ANY learned model of it therefore climbs to
the no-better-than-predicting-the-mean level within roughly 1000 steps, however much data
it was given -- the limit is set by the system, not by the model. Anything that rolls a
learned model forward here should measure that horizon rather than assume one.

Two calling conventions, both supported:

    DoublePendulumEnv({'tau_max': 1.0})                # one config dict (RLlib style)
    gym.make('DoublePendulum-v0', tau_max=1.0)         # keyword arguments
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

    #: render_fps is replaced per instance in __init__, because dt is configurable.
    metadata = {'render_modes': ['rgb_array', 'human'], 'render_fps': 100}

    def __init__(self, env_config=None, render_mode=None, **kwargs):
        c = dict(DEFAULTS)
        # Two calling conventions, deliberately:
        #
        #   DoublePendulumEnv({'tau_max': 2.0})          parc_rl and RLlib pass ONE dict
        #   gym.make('DoublePendulum-v0', tau_max=2.0)   what a Gymnasium user writes
        #
        # env_config is LENIENT about unknown keys: parc_rl copies bookkeeping of its own
        # into real_env_config (see _register.WorkerRegistrar) and refusing to build on a
        # key we do not recognise would break that. Keyword arguments are STRICT: someone
        # who writes tau_maxx=2.0 at a gym.make call must hear about it, not silently get
        # the default.
        c.update(env_config or {})
        unknown = sorted(set(kwargs) - set(DEFAULTS))
        if unknown:
            raise TypeError('unknown keyword argument(s): %s. Valid ones are %s'
                            % (', '.join(unknown), ', '.join(sorted(DEFAULTS))))
        c.update(kwargs)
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

        # The velocity bounds are infinite rather than qdt_limit. The step that trips the
        # blow-up test is itself returned to the caller, and its velocity is by definition
        # just PAST qdt_limit -- so a finite bound here would declare a space that the
        # environment's own last observation falls outside of, which wrappers are entitled
        # to rely on. qdt_limit stays what it was: the termination rule, not a clamp.
        #
        # Gymnasium's env_checker warns that an infinite bound is "probably too low/high".
        # That warning is expected here and is not a defect: every MuJoCo environment in
        # Gymnasium itself trips it. The alternative, which Acrobot-v1 and Pendulum-v1
        # take, is to CLIP the velocity into the declared range as part of the dynamics --
        # and clipping velocity injects or removes energy, which would break the energy
        # conservation this plant is checked by (test_energy_is_conserved).
        obs_high = np.array([1.0, 1.0, 1.0, 1.0, np.inf, np.inf], dtype=np.float64)
        self.observation_space = spaces.Box(-obs_high, obs_high, dtype=np.float64)
        self.action_space = spaces.Box(-self.tau_max, self.tau_max,
                                       shape=(self.act_dim,), dtype=np.float64)

        if render_mode is not None and render_mode not in self.metadata['render_modes']:
            raise ValueError('render_mode must be None or one of %s, got %r'
                             % (self.metadata['render_modes'], render_mode))
        self.render_mode = render_mode
        self.metadata = dict(type(self).metadata)
        self.metadata['render_fps'] = max(1, int(round(1.0 / self.dt)))
        self._fig = self._ax = self._canvas = None
        self._trail = []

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
            self.qdt = rng.normal(0.0, self.qdt_noise, 2)
        else:
            # Exploring starts. Angles over the whole circle; velocities uniform on a range
            # chosen by measurement, not guess: U(-2, 2) keeps 93% of draws inside the
            # energy band the task lives in (hanging-at-rest to upright-at-rest) while a
            # wider spread wastes most of the buffer on fast spinning the task never does,
            # and all of it stays far short of qdt_limit, so a reset never lands in a state
            # the episode would immediately terminate from.
            self.q = rng.uniform(-np.pi, np.pi, 2)
            self.qdt = rng.uniform(-self.wide_qdt, self.wide_qdt, 2)
        self._trail = []
        if self.render_mode == 'human':
            self.render()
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
        if self.render_mode == 'human':
            self.render()
        return obs, float(reward), terminated, truncated, info

    # ---- rendering -------------------------------------------------------------------
    # The arm is drawn by `render.draw_arm`, the same function the README's GIFs use, so
    # what `render()` returns cannot drift away from the published figures. matplotlib is
    # an OPTIONAL dependency: it is imported here, on the first frame, and never at import
    # time, so the plant itself keeps needing only numpy and gymnasium.

    def _ensure_figure(self):
        if self._fig is not None:
            return
        try:
            from matplotlib.figure import Figure
        except ImportError:
            raise ImportError(
                'rendering needs matplotlib, which is an optional dependency of this '
                'package. Install it with:  pip install "gym-double-pendulum[render]"')
        if self.render_mode == 'human':
            import matplotlib.pyplot as plt
            plt.ion()
            self._fig, self._ax = plt.subplots(figsize=(4.6, 4.6), dpi=100)
        else:
            # rgb_array goes straight to an Agg canvas and never touches pyplot, so
            # rendering a frame cannot open a window, and cannot disturb a backend the
            # caller chose for themselves.
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            self._fig = Figure(figsize=(4.6, 4.6), dpi=100)
            FigureCanvasAgg(self._fig)
            self._ax = self._fig.add_subplot(111)
        self._canvas = self._fig.canvas
        self._fig.patch.set_facecolor('white')
        self._fig.subplots_adjust(left=.02, right=.98, top=.93, bottom=.02)

    def render(self):
        """One frame: an (H, W, 3) uint8 array for 'rgb_array', None for 'human'."""
        if self.render_mode is None:
            gym.logger.warn(
                'render() called with render_mode=None, so there is nothing to draw. '
                'Pass it at construction: gym.make(env_id, render_mode="rgb_array").')
            return None

        from double_pendulum.render import ARM_A, MUTED, draw_arm, setup_axes

        self._ensure_figure()
        reach = self.l1 + self.l2
        self._trail.append(tip_xy(self.q[0], self.q[1], self.l1, self.l2))
        if len(self._trail) > 60:            # a fading tail, not the whole history
            self._trail.pop(0)
        setup_axes(self._ax, reach)
        draw_arm(self._ax, self.q, self.l1, self.l2, color=ARM_A, trail=self._trail)
        self._ax.text(0.5, 1.005,
                      't = %5.2f s    tip height = %+.2f  (+1 = inverted)'
                      % (self.n_episode_steps * self.dt, self.tip_height() / reach),
                      transform=self._ax.transAxes, fontsize=8.6, color=MUTED,
                      ha='center', va='bottom', family='monospace')
        self._canvas.draw()

        if self.render_mode == 'human':
            import matplotlib.pyplot as plt
            plt.pause(1.0 / self.metadata['render_fps'])
            return None
        return np.asarray(self._canvas.buffer_rgba())[:, :, :3].copy()

    def close(self):
        if self._fig is not None and self.render_mode == 'human':
            import matplotlib.pyplot as plt
            plt.close(self._fig)
        self._fig = self._ax = self._canvas = None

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
