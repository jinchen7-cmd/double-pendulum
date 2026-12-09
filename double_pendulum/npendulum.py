'''Planar N-link pendulum as a Gymnasium environment, with N chosen by the caller.

`DoublePendulumEnv` is deliberately left alone. This is a separate class rather than an
`n_links` switch bolted onto it, because the two-link environment is the one that is
tested, published and currently under review, and widening it in place would put every
one of those at risk to add a feature none of them use.

At n = 2 this environment IS the double pendulum: same dynamics (checked against
`acrobot.py` to 1e-13 in `test_nlink.py`), same observation layout, same reward, same
reset distributions. `test_nlink.py` pins that equivalence by stepping both environments
from the same seed and comparing trajectories.

    from double_pendulum.npendulum import NPendulumEnv

    env = NPendulumEnv(n_links=5)              # a five-link chain, all joints driven
    env = NPendulumEnv(n_links=5, actuated='tip')     # only the outermost joint
    env = NPendulumEnv(n_links=4, actuated=[0, 2])    # joints 0 and 2 only

A NOTE ON STEP SIZE
-------------------
The default `dt = 0.01` is a measured choice for n = 2 and is NOT adequate for a long
chain. Unforced energy drift over 10 s, from a large-amplitude start, with the default
links:

    n = 2   9.9e-08        n = 5   1.2e-03
    n = 3   2.2e-05        n = 6   7.0e-04
    n = 4   1.1e-04        n = 7   1.8e-02

The equations are fine -- halving dt cuts the drift roughly 16x, as a fourth-order
integrator should -- but the plant gets stiffer and more chaotic with every link, and at
n >= 4 a step that was accurate for two links is visibly leaking energy.

`dt` therefore defaults to None, meaning `recommended_dt(n)`: a step size that keeps the
drift near the two-link figure. An explicit `dt` is always honoured, but the constructor
WARNS when it is looser than the recommendation rather than silently producing a
trajectory that is not a solution of the equations it claims to integrate. At n = 2,
`recommended_dt(2)` is 0.01, so the double pendulum is unaffected.
'''

import warnings

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:                                           # pragma: no cover
    raise ImportError('gymnasium is required for NPendulumEnv; the dynamics in '
                      'double_pendulum.nlink need only numpy')

from double_pendulum.nlink import (default_properties, energy, forward_dynamics,  # noqa: F401
                                   joint_xy, n_links as _count, rk4_step, tip_xy,
                                   unpack, upright_energy)
from double_pendulum.acrobot import GRAVITY, wrap
from double_pendulum.reward import tolerance

__all__ = ['NPendulumEnv', 'NPENDULUM_DEFAULTS', 'nlink_reward', 'recommended_dt',
           'resolve_actuated']

#: Defaults. Everything `DoublePendulumEnv` takes, plus `n_links`.
NPENDULUM_DEFAULTS = {
    'n_links': 2,                 # how many links in the chain. 1 is a simple pendulum.
    'dt': None,                   # integrator step; None = recommended_dt(n_links)
    'actuated': 'all',            # 'all' | 'tip' | 'base' | a list of joint indices
    'tau_max': 1.0,               # torque limit per actuated joint, N m
    'gravity': GRAVITY,
    'vel_margin': 8.0,            # rad/s at which the reward's velocity factor has decayed
    'ctrl_cost': 1.0,             # weight on the small-control factor (0 = ignore effort)
    'max_episode_steps': 1000,
    'reset_mode': 'wide',         # 'wide' | 'hanging'
    'wide_qdt': 2.0,
    'hanging_frac': 0.25,
    'q_noise': 0.05,
    'qdt_noise': 0.05,
    'qdt_limit': 50.0,
    'properties': None,           # 4n link parameters; None = n standard acrobot links
    'warn_on_dt': True,           # warn when dt is too loose for this many links
}

#: Named actuation patterns. Anything else must be an explicit list of joint indices.
#: The two-link names are accepted at n = 2 so a double-pendulum config keeps working.
_NAMED = {'all': None, 'tip': (-1,), 'base': (0,), 'last': (-1,), 'first': (0,),
          'both': (0, 1), 'elbow': (1,), 'shoulder': (0,)}


def resolve_actuated(actuated, n):
    '''Which joint indices take a torque. Returns a sorted tuple in [0, n).'''
    if isinstance(actuated, str):
        if actuated not in _NAMED:
            raise ValueError('actuated must be one of %s or a list of joint indices, '
                             'got %r' % (sorted(_NAMED), actuated))
        if actuated in ('both', 'elbow', 'shoulder') and n != 2:
            raise ValueError("actuated=%r is a two-link name and this chain has %d "
                             "links; use 'all', 'tip', 'base' or a list of indices"
                             % (actuated, n))
        idx = _NAMED[actuated]
        idx = tuple(range(n)) if idx is None else idx
    else:
        idx = tuple(actuated)
        if not idx:
            raise ValueError('actuated must name at least one joint')
    out = sorted({i % n if -n <= i < n else i for i in idx})
    for i in out:
        if not 0 <= i < n:
            raise ValueError('joint index %d is outside a chain of %d links' % (i, n))
    return tuple(out)


def recommended_dt(n):
    '''A step size that holds the unforced energy drift near the two-link figure.

    Measured, not derived: the drift at a fixed dt grows by roughly an order of magnitude
    every link or two, and RK4 buys back a factor of 16 per halving, so one halving every
    extra link past two keeps pace without being wasteful.
    '''
    return 0.01 if n <= 2 else 0.01 / 2.0 ** (n - 2)


def nlink_reward(obs, u, lengths, tau_max=1.0, vel_margin=8.0, ctrl_cost=1.0):
    '''`reward.acrobot_reward`, generalised to n links. Identical to it at n = 2.

        obs = [cos q0, sin q0, ..., cos q_{n-1}, sin q_{n-1}, dq0, ..., dq_{n-1}]
        u   = the action: one torque per ACTUATED joint

    Returns a value in [0, 1]: 0 with the chain hanging straight down, approaching 1 with
    the tip at the top, the joints still and little torque being spent.
    '''
    z = np.asarray(obs, dtype=float).reshape(-1)
    l = np.asarray(lengths, dtype=float).reshape(-1)
    n = l.size
    cos_q, sin_q, dq = z[0:2 * n:2], z[1:2 * n:2], z[2 * n:]

    # cos of the ABSOLUTE angles, by chaining the angle-addition formula -- the n-link
    # form of `cos12 = cos1 * cos2 - sin1 * sin2`. Exact in the observation, so the
    # reward never needs the hidden state.
    c, s = cos_q[0], sin_q[0]
    height = -l[0] * c
    for i in range(1, n):
        c, s = c * cos_q[i] - s * sin_q[i], s * cos_q[i] + c * sin_q[i]
        height = height - l[i] * c
    height = height / l.sum()
    upright = (height + 1.0) / 2.0

    if ctrl_cost:
        uu = np.asarray(u, dtype=float).reshape(-1)
        scaled = uu / tau_max if tau_max else uu
        small_control = min(float(tolerance(v, margin=1, value_at_margin=0,
                                            sigmoid='quadratic')) for v in scaled)
        small_control = (4.0 + small_control) / 5.0
        small_control = 1.0 + ctrl_cost * (small_control - 1.0)
    else:
        small_control = 1.0

    slow = min(float(tolerance(v, margin=vel_margin)) for v in dq)
    small_velocity = (1.0 + slow) / 2.0
    return float(upright * small_control * small_velocity)


class NPendulumEnv(gym.Env):
    '''Planar chain of n links under gravity, with a configurable set of actuated joints.'''

    metadata = {'render_modes': ['rgb_array', 'human'], 'render_fps': 100}

    def __init__(self, env_config=None, render_mode=None, **kwargs):
        c = dict(NPENDULUM_DEFAULTS)
        # Same two conventions as DoublePendulumEnv: env_config lenient, kwargs strict.
        c.update(env_config or {})
        unknown = sorted(set(kwargs) - set(NPENDULUM_DEFAULTS))
        if unknown:
            raise TypeError('unknown keyword argument(s): %s. Valid ones are %s'
                            % (', '.join(unknown), ', '.join(sorted(NPENDULUM_DEFAULTS))))
        c.update(kwargs)
        self.config = c

        if c['properties'] is None:
            self.n = int(c['n_links'])
            if self.n < 1:
                raise ValueError('n_links must be at least 1, got %d' % self.n)
            self.properties = default_properties(self.n)
        else:
            self.properties = np.asarray(c['properties'], dtype=float).reshape(-1)
            self.n = _count(self.properties)
            if 'n_links' in (env_config or {}) or 'n_links' in kwargs:
                if int(c['n_links']) != self.n:
                    raise ValueError('n_links=%d disagrees with properties, which '
                                     'describes %d links' % (int(c['n_links']), self.n))
        _m, self.lengths, _lc, _I = unpack(self.properties)

        rec = recommended_dt(self.n)
        # dt=None means "whatever this many links needs". An id can then leave the step
        # size out entirely, so gym.make('NPendulum-v0', n_links=7) is integrated properly
        # instead of inheriting a step chosen for some other chain length.
        self.dt = rec if c['dt'] is None else float(c['dt'])
        if c['warn_on_dt'] and self.dt > rec * 1.000001:
            warnings.warn(
                'dt=%g for a %d-link chain: unforced energy drift will be visible. '
                'recommended_dt(%d) is %g. Pass warn_on_dt=False to silence this.'
                % (self.dt, self.n, self.n, rec), RuntimeWarning, stacklevel=2)

        self.actuated = c['actuated']
        self.actuated_idx = resolve_actuated(self.actuated, self.n)
        self.act_dim = len(self.actuated_idx)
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

        self._rew_kwargs = {'lengths': self.lengths.copy(),
                            'tau_max': self.tau_max,
                            'vel_margin': float(c['vel_margin']),
                            'ctrl_cost': float(c['ctrl_cost'])}

        # Velocities are unbounded for the same reason as in DoublePendulumEnv: the step
        # that trips the blow-up test is returned to the caller, and clipping velocity
        # would inject or remove energy and break the conservation check.
        obs_high = np.concatenate([np.ones(2 * self.n), np.full(self.n, np.inf)])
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

        self.q = np.zeros(self.n)
        self.qdt = np.zeros(self.n)
        self.n_episode_steps = 0

    # ---- the MDP ---------------------------------------------------------------------
    def reward_kwargs(self):
        '''Exactly what the reward must be configured with to match this env.'''
        out = dict(self._rew_kwargs)
        out['lengths'] = out['lengths'].copy()
        return out

    def _obs(self):
        z = np.empty(3 * self.n, dtype=np.float64)
        z[0:2 * self.n:2] = np.cos(self.q)
        z[1:2 * self.n:2] = np.sin(self.q)
        z[2 * self.n:] = self.qdt
        return z

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.n_episode_steps = 0
        n = self.n
        if self.reset_mode == 'hanging' or rng.random() < self.hanging_frac:
            self.q = wrap(rng.normal(0.0, self.q_noise, n))
            self.qdt = rng.normal(0.0, self.qdt_noise, n)
        else:
            self.q = rng.uniform(-np.pi, np.pi, n)
            self.qdt = rng.uniform(-self.wide_qdt, self.wide_qdt, n)
        self._trail = []
        if self.render_mode == 'human':
            self.render()
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(-1),
                    -self.tau_max, self.tau_max)
        if a.size != self.act_dim:
            raise ValueError('action has %d entries, this env drives joints %s (%d)'
                             % (a.size, list(self.actuated_idx), self.act_dim))
        tau = np.zeros(self.n)
        tau[list(self.actuated_idx)] = a
        self.q, self.qdt, q2dt = rk4_step(self.q, self.qdt, tau, self.properties,
                                          self.dt, self.gravity)
        self.n_episode_steps += 1

        obs = self._obs()
        reward = nlink_reward(obs, a, **self._rew_kwargs)
        terminated = bool(np.any(np.abs(self.qdt) > self.qdt_limit) or
                          not np.all(np.isfinite(obs)))
        truncated = bool(self.n_episode_steps >= self.max_episode_steps)

        x, y = tip_xy(self.q, self.lengths)
        info = {'x': float(x), 'y': float(y), 'height': float(y),
                'height_norm': float(y / self.lengths.sum()),
                'energy': energy(self.q, self.qdt, self.properties, self.gravity),
                'energy_target': upright_energy(self.properties, self.gravity),
                'tau': tau.copy(), 'q2dt': np.asarray(q2dt).copy()}
        if self.render_mode == 'human':
            self.render()
        return obs, float(reward), terminated, truncated, info

    # ---- rendering -------------------------------------------------------------------
    def _ensure_figure(self):
        reach = float(self.lengths.sum())
        if self._fig is not None:
            return
        if self.render_mode == 'human':
            import matplotlib.pyplot as plt
            plt.ion()
            self._fig, self._ax = plt.subplots(figsize=(4.6, 4.6))
            self._canvas = None
        else:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            self._fig = Figure(figsize=(4.6, 4.6), dpi=100)
            self._canvas = FigureCanvasAgg(self._fig)
            self._ax = self._fig.add_subplot(111)
        self._ax.set_xlim(-reach * 1.12, reach * 1.12)
        self._ax.set_ylim(-reach * 1.12, reach * 1.12)
        self._ax.set_aspect('equal')
        self._ax.axis('off')

    def render(self):
        if self.render_mode is None:
            return None
        self._ensure_figure()
        ax = self._ax
        ax.clear()
        reach = float(self.lengths.sum())
        ax.set_xlim(-reach * 1.12, reach * 1.12)
        ax.set_ylim(-reach * 1.12, reach * 1.12)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.axhline(0.0, color='#c7ccd4', lw=1.1, zorder=0)
        p = joint_xy(self.q, self.lengths)
        self._trail.append(p[-1].copy())
        if len(self._trail) > 220:
            self._trail.pop(0)
        if len(self._trail) > 1:
            t = np.asarray(self._trail)
            ax.plot(t[:, 0], t[:, 1], '-', lw=1.2, color='#2563eb', alpha=.35, zorder=1)
        ax.plot(p[:, 0], p[:, 1], '-', lw=4.0, color='#2563eb',
                solid_capstyle='round', zorder=3)
        ax.plot(p[1:-1, 0], p[1:-1, 1], 'o', ms=6.0, color='#2563eb', zorder=4)
        ax.plot(p[-1, 0], p[-1, 1], 'o', ms=9.0, color='#2563eb', zorder=4,
                markeredgecolor='white', markeredgewidth=1.3)
        ax.plot([0], [0], 'o', ms=7, color='#9aa2ae', zorder=5)

        if self.render_mode == 'human':
            import matplotlib.pyplot as plt
            plt.pause(max(1e-6, self.dt))
            return None
        self._canvas.draw()
        w, h = self._canvas.get_width_height()
        buf = np.frombuffer(self._canvas.buffer_rgba(), dtype=np.uint8)
        return buf.reshape(h, w, 4)[:, :, :3].copy()

    def close(self):
        if self._fig is not None and self.render_mode == 'human':
            import matplotlib.pyplot as plt
            plt.close(self._fig)
        self._fig = self._ax = self._canvas = None

    # ---- helpers ---------------------------------------------------------------------
    def set_state(self, q, qdt):
        self.q = wrap(np.asarray(q, dtype=float).reshape(-1))
        self.qdt = np.asarray(qdt, dtype=float).reshape(-1)
        return self._obs()

    def state_from_obs(self, z):
        '''(q, qdt) back out of an observation -- the inverse of `_obs`.'''
        z = np.asarray(z, dtype=float).reshape(-1)
        n = self.n
        return np.arctan2(z[1:2 * n:2], z[0:2 * n:2]), z[2 * n:].copy()

    def tip_height(self):
        return float(tip_xy(self.q, self.lengths)[1])

    def __repr__(self):
        return ('NPendulumEnv(n_links=%d, actuated=%s, tau_max=%g, dt=%g)'
                % (self.n, list(self.actuated_idx), self.tau_max, self.dt))
