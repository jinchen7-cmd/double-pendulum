'''Tests for the acrobot environment.

    python double_pendulum/test_acrobot.py          # no pytest needed
    pytest double_pendulum/test_acrobot.py

The load-bearing one is `test_energy_is_conserved`. Every other property here would still
hold if the gravity vector had the wrong sign or the mass matrix the wrong coupling;
conservation of energy under an unforced rollout would not, and it is checked from a
large-amplitude chaotic start where any inconsistency between H, C and G shows up fast.
'''
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from double_pendulum.acrobot import (ACROBOT_PROPERTIES, GRAVITY, as_torque_pair,  # noqa: E402
                                     coriolis_terms, energy, forward_dynamics,
                                     gravity_terms, inertia_terms, rk4_step, tip_height,
                                     tip_xy, upright_energy, wrap)
from double_pendulum.callbacks import project_acrobot  # noqa: E402
from double_pendulum.env import ACTUATION, AcrobotEnv, DoublePendulumEnv  # noqa: E402
from double_pendulum.reward import acrobot_reward, tolerance  # noqa: E402

P = ACROBOT_PROPERTIES
DT = 0.01


# ---- dynamics -------------------------------------------------------------------------
def test_energy_is_conserved():
    '''Unforced, the total energy must not move. The check on H, C and G all agreeing.'''
    for q0 in ([2.0, 1.0], [0.5, -2.5], [3.0, 3.0], [-1.0, 2.0]):
        q, qd = np.array(q0), np.array([0.0, 0.0])
        E0 = energy(q, qd, P)
        worst = 0.0
        for _ in range(1000):                       # 10 s
            q, qd, _ = rk4_step(q, qd, 0.0, P, DT)
            worst = max(worst, abs(energy(q, qd, P) - E0))
        assert worst < 1e-5, 'energy drifted %.3e from %s' % (worst, q0)


def test_equilibria():
    '''Hanging and inverted, both at rest, are fixed points of the unforced dynamics.'''
    for q0 in ([0.0, 0.0], [np.pi, 0.0]):
        q, qd = np.array(q0), np.zeros(2)
        for _ in range(500):
            q, qd, _ = rk4_step(q, qd, 0.0, P, DT)
        assert np.abs(wrap(q - np.array(q0))).max() < 1e-9
        assert np.abs(qd).max() < 1e-9


def test_torque_does_work():
    '''A constant elbow torque must change the energy; zero torque must not.'''
    q, qd = np.array([0.3, 0.0]), np.zeros(2)
    E0 = energy(q, qd, P)
    for _ in range(100):
        q, qd, _ = rk4_step(q, qd, 1.0, P, DT)
    assert abs(energy(q, qd, P) - E0) > 1e-3


def test_gravity_sign():
    '''Released from horizontal, the arm must fall, i.e. the tip height must decrease.'''
    q, qd = np.array([np.pi / 2, 0.0]), np.zeros(2)
    h0 = tip_height(q[0], q[1], 1.0, 1.0)
    for _ in range(20):
        q, qd, _ = rk4_step(q, qd, 0.0, P, DT)
    assert tip_height(q[0], q[1], 1.0, 1.0) < h0


def test_geometry():
    '''The two poles of the task are where the convention says they are.'''
    assert np.allclose(tip_xy(0.0, 0.0, 1.0, 1.0), (0.0, -2.0))      # hanging
    assert np.allclose(tip_xy(np.pi, 0.0, 1.0, 1.0), (0.0, 2.0), atol=1e-12)  # inverted
    assert np.isclose(upright_energy(P) - energy(np.zeros(2), np.zeros(2), P), 39.2)


def test_mass_matrix_is_symmetric_and_positive_definite():
    for q2 in np.linspace(-np.pi, np.pi, 41):
        H11, H12, H21, H22, _h = inertia_terms(q2, P)
        assert H12 == H21
        assert H11 > 0 and H22 > 0 and (H11 * H22 - H12 * H21) > 0


def test_matches_tracking_arm_when_available():
    '''H and C are duplicated from tracking_arm/arm.py; pin them so they cannot drift.

    Skipped when that package is absent -- this one does not depend on it.
    '''
    try:
        from tracking_arm.arm import coriolis_terms as ref_c, inertia_terms as ref_i
    except Exception:
        print('   (skipped: tracking_arm not importable)')
        return
    rng = np.random.default_rng(0)
    for _ in range(200):
        q2 = rng.uniform(-np.pi, np.pi)
        d1, d2 = rng.uniform(-5, 5, 2)
        assert np.allclose(inertia_terms(q2, P), ref_i(q2, P), rtol=0, atol=1e-15)
        h = inertia_terms(q2, P)[4]
        assert np.allclose(coriolis_terms(d1, d2, h), ref_c(d1, d2, h), rtol=0, atol=1e-15)


def test_forward_dynamics_matches_hand_solve():
    '''Independent check of the 2x2 solve: H a + C + G must reproduce the applied torque.'''
    rng = np.random.default_rng(1)
    for _ in range(200):
        q1, q2 = rng.uniform(-np.pi, np.pi, 2)
        d1, d2 = rng.uniform(-5, 5, 2)
        tau = rng.uniform(-3, 3)
        a1, a2 = forward_dynamics(q1, q2, d1, d2, 0.0, tau, P)
        H11, H12, H21, H22, h = inertia_terms(q2, P)
        C1, C2 = coriolis_terms(d1, d2, h)
        G1, G2 = gravity_terms(q1, q2, P)
        assert abs(H11 * a1 + H12 * a2 + C1 + G1 - 0.0) < 1e-9
        assert abs(H21 * a1 + H22 * a2 + C2 + G2 - tau) < 1e-9


# ---- reward ---------------------------------------------------------------------------
def test_reward_poles():
    env = AcrobotEnv({})
    k = env.reward_kwargs()
    down = env.set_state([0.0, 0.0], [0.0, 0.0])
    up = env.set_state([np.pi, 0.0], [0.0, 0.0])
    assert acrobot_reward(down, [0.0], **k) < 1e-12
    assert abs(acrobot_reward(up, [0.0], **k) - 1.0) < 1e-12
    assert acrobot_reward(up, [1.0], **k) < acrobot_reward(up, [0.0], **k)
    spinning = env.set_state([np.pi, 0.0], [8.0, 0.0])
    assert acrobot_reward(spinning, [0.0], **k) < acrobot_reward(up, [0.0], **k)


def test_reward_height_is_exact_in_the_observation():
    '''The reward's height term must equal the env's own geometry, at any pose.'''
    env = AcrobotEnv({})
    k = env.reward_kwargs()
    rng = np.random.default_rng(2)
    for _ in range(300):
        q = rng.uniform(-np.pi, np.pi, 2)
        z = env.set_state(q, [0.0, 0.0])
        cos12 = z[0] * z[2] - z[1] * z[3]
        from_obs = (-k['l1'] * z[0] - k['l2'] * cos12)
        assert abs(from_obs - tip_height(q[0], q[1], k['l1'], k['l2'])) < 1e-12
        # and the reward is monotone in it, at fixed zero velocity and torque
        assert abs(acrobot_reward(z, [0.0], **k)
                   - (from_obs / (k['l1'] + k['l2']) + 1.0) / 2.0) < 1e-12


def test_reward_is_bounded():
    env = AcrobotEnv({})
    k = env.reward_kwargs()
    rng = np.random.default_rng(3)
    for _ in range(500):
        z = env.set_state(rng.uniform(-np.pi, np.pi, 2), rng.uniform(-20, 20, 2))
        r = acrobot_reward(z, rng.uniform(-1, 1, 2), **k)
        assert 0.0 <= r <= 1.0 and np.isfinite(r)


def test_tolerance_matches_dm_control_when_available():
    """Our tolerance() is a reimplementation; pin it to the real one when it is present.

    Skipped when dm_control is absent -- that is the whole point of reimplementing it.
    """
    try:
        from dm_control.utils.rewards import tolerance as ref
    except Exception:
        print('   (skipped: dm_control not importable)')
        return
    grid = np.concatenate([np.linspace(-30, 30, 601), [0.0, 1e-12, -1e-12]])
    worst = 0.0
    for v in grid:                                   # the velocity factor: gaussian
        for m in (1.0, 5.0, 8.0, 20.0):
            worst = max(worst, abs(tolerance(v, margin=m) - float(ref(v, margin=m))))
    for v in grid:                                   # the effort factor: quadratic
        a = tolerance(v, margin=1, value_at_margin=0, sigmoid='quadratic')
        b = float(ref(v, margin=1, value_at_margin=0, sigmoid='quadratic'))
        worst = max(worst, abs(a - b))
    assert worst < 1e-12, 'tolerance drifted from dm_control by %.3e' % worst


# ---- projection -----------------------------------------------------------------------
def test_projection():
    env = AcrobotEnv({})
    z = env.set_state([1.1, -0.4], [2.0, -3.0])
    assert np.allclose(project_acrobot(z), z, atol=1e-15)        # no-op on a valid obs
    bad = z.copy()
    bad[0] *= 0.3
    bad[2] *= 7.0
    out = project_acrobot(bad)
    assert abs(np.hypot(out[0], out[1]) - 1.0) < 1e-12
    assert abs(np.hypot(out[2], out[3]) - 1.0) < 1e-12
    assert np.allclose(out[4:], z[4:])                           # velocities untouched
    assert np.allclose(project_acrobot(out), out, atol=1e-15)    # idempotent
    assert np.all(np.isfinite(project_acrobot(np.zeros(6))))     # degenerate input


# ---- environment ----------------------------------------------------------------------
def test_spaces_and_clipping():
    for mode, dim in (('both', 2), ('elbow', 1), ('shoulder', 1)):
        env = DoublePendulumEnv({'tau_max': 1.0, 'actuated': mode})
        assert env.observation_space.shape == (6,)
        assert env.action_space.shape == (dim,), mode
        env.reset(seed=0)
        _o, _r, _t, _tr, info = env.step([50.0] * dim)
        live = list(ACTUATION[mode])
        assert np.allclose(np.abs(info['tau'])[live], 1.0)       # clipped, not rejected
        dead = [i for i in (0, 1) if i not in live]
        assert all(info['tau'][i] == 0.0 for i in dead), 'unactuated joint got torque'


def test_two_actuators():
    """Both joints must be driven, independently.

    'one on the top of the first pole' is the SHOULDER (index 0, the fixed pivot);
    'one on the top of the second pole' is the ELBOW (index 1, between the links).
    """
    env = DoublePendulumEnv({'actuated': 'both', 'reset_mode': 'hanging'})
    assert env.act_dim == 2
    assert ACTUATION['both'] == (0, 1)

    # the action maps to the joints in that order, and nothing leaks between them
    env.set_state([0.0, 0.0], [0.0, 0.0])
    _o, _r, _t, _tr, info = env.step([0.4, -0.9])
    assert info['tau_shoulder'] == 0.4 and info['tau_elbow'] == -0.9

    # shoulder-only, elbow-only and both must produce three different motions
    outs = []
    for a in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0]):
        env.set_state([0.0, 0.0], [0.0, 0.0])
        for _ in range(50):
            env.step(a)
        outs.append(env.q.copy())
    assert not np.allclose(outs[0], outs[1]), 'the two torques act identically'
    assert not np.allclose(outs[0], outs[2]) and not np.allclose(outs[1], outs[2])

    # a shoulder torque ALONE must move the shoulder -- the acrobot cannot do this
    env.set_state([0.0, 0.0], [0.0, 0.0])
    for _ in range(20):
        env.step([1.0, 0.0])
    assert abs(env.q[0]) > 1e-4

    # a wrong-sized action is refused rather than silently padded
    try:
        env.step([1.0])
    except ValueError:
        pass
    else:
        raise AssertionError('a 1-entry action must be refused by a 2-actuator env')


def test_as_torque_pair():
    assert as_torque_pair(0.7) == (0.0, 0.7)        # scalar = elbow only (acrobot)
    assert as_torque_pair([0.3, 0.7]) == (0.3, 0.7)
    try:
        as_torque_pair([1, 2, 3])
    except ValueError:
        pass
    else:
        raise AssertionError('a 3-entry torque must be refused')


def test_fully_actuated_can_reach_the_top():
    """The point of two actuators: unlike the acrobot, it can simply lift the arm.

    A crude PD to the upright suffices. If this fails, the second torque is not reaching
    the plant.
    """
    env = DoublePendulumEnv({'actuated': 'both', 'tau_max': 40.0,
                             'reset_mode': 'hanging', 'max_episode_steps': 3000})
    env.reset(seed=0)
    env.set_state([0.0, 0.0], [0.0, 0.0])
    best = -2.0
    for _ in range(3000):
        err = wrap(np.array([np.pi, 0.0]) - env.q)
        env.step(np.clip(60.0 * err - 14.0 * env.qdt, -40.0, 40.0))
        best = max(best, env.tip_height() / 2.0)
    assert best > 0.95, 'fully actuated arm never reached the top (best %.2f)' % best


def test_determinism():
    a, b = AcrobotEnv({}), AcrobotEnv({})
    o1, _ = a.reset(seed=7)
    o2, _ = b.reset(seed=7)
    assert np.allclose(o1, o2)
    for t in range(50):
        r1 = a.step([0.3, -0.2])
        r2 = b.step([0.3, -0.2])
        assert np.allclose(r1[0], r2[0]) and r1[1] == r2[1]


def test_state_from_obs_round_trip():
    env = AcrobotEnv({})
    rng = np.random.default_rng(4)
    for _ in range(100):
        q = wrap(rng.uniform(-np.pi, np.pi, 2))
        qd = rng.uniform(-10, 10, 2)
        q2, qd2 = AcrobotEnv.state_from_obs(env.set_state(q, qd))
        assert np.abs(wrap(q2 - q)).max() < 1e-12
        assert np.allclose(qd2, qd)


def test_reset_modes():
    hang = AcrobotEnv({'reset_mode': 'hanging'})
    E = []
    for s in range(50):
        hang.reset(seed=s)
        E.append(energy(hang.q, hang.qdt, P))
    assert max(E) < -19.0, 'hanging resets must start at the bottom, got %.2f' % max(E)

    wide = AcrobotEnv({'reset_mode': 'wide'})
    E = []
    for s in range(600):
        wide.reset(seed=s)
        E.append(energy(wide.q, wide.qdt, P))
    E = np.array(E)
    # covers the task band, AND the true start, which a pure uniform draw misses
    assert ((E >= -19.6) & (E <= 19.6)).mean() > 0.85
    assert (E < -17.0).mean() > 0.10
    assert (E > 0).mean() > 0.15

    try:
        AcrobotEnv({'reset_mode': 'sideways'})
    except ValueError:
        pass
    else:
        raise AssertionError('an unknown reset_mode must be refused')


def test_episode_terminates_on_truncation_only():
    env = AcrobotEnv({'max_episode_steps': 100, 'reset_mode': 'hanging'})
    env.reset(seed=0)
    for t in range(100):
        _o, _r, term, trunc, _i = env.step(np.zeros(env.act_dim))
    assert not term and trunc


def test_registration():
    """The env installs itself into parc_rl. Skipped where parc_rl is not present.

    parc_rl is an OPTIONAL dependency: this environment is published and used on its own,
    so its test suite has to pass without it.
    """
    try:
        from parc_rl import dynamics_callbacks, registry, reward_fns
    except ImportError:
        print('   (skipped: parc_rl not importable)')
        return
    import double_pendulum  # noqa: F401  importing installs them
    assert registry.DoublePendulumEnv is DoublePendulumEnv
    assert registry.AcrobotEnv is AcrobotEnv
    assert reward_fns.acrobot_reward is acrobot_reward
    assert dynamics_callbacks.project_acrobot is project_acrobot


def test_worker_registrar_survives_pickling():
    """The mechanism that gets this env into RLlib's worker processes.

    Unpickling a WorkerRegistrar calls register(), which needs parc_rl, so this is
    skipped where parc_rl is absent -- see test_registration.
    """
    import pickle

    try:
        import parc_rl  # noqa: F401
    except ImportError:
        print('   (skipped: parc_rl not importable)')
        return
    from double_pendulum._register import WorkerRegistrar
    assert isinstance(pickle.loads(pickle.dumps(WorkerRegistrar())), WorkerRegistrar)


# ---- the Gymnasium-facing surface -----------------------------------------------------
def test_gym_make_accepts_keyword_arguments():
    '''`gym.make(id, tau_max=2.0)` is what a Gymnasium user writes.

    The env takes an RLlib-style config dict, and the ids are registered with one already
    bound, so keyword arguments have to merge over it rather than collide with it. This
    used to raise TypeError for EVERY keyword, render_mode included.
    '''
    import gymnasium as gym
    import double_pendulum  # noqa: F401

    env = gym.make('DoublePendulum-v0', tau_max=2.0).unwrapped
    assert env.tau_max == 2.0, env.tau_max
    assert env.action_space.high[0] == 2.0, env.action_space
    # the id's own config still applies where the caller said nothing
    assert env.actuated == 'both' and env.reset_mode == 'wide'

    one = gym.make('Acrobot-continuous-v0', actuated='elbow', max_episode_steps=50)
    assert one.unwrapped.act_dim == 1


def test_unknown_keyword_argument_is_refused():
    '''A typo at a gym.make call must not silently fall back to the default.'''
    try:
        DoublePendulumEnv(tau_maxx=2.0)
    except TypeError as e:
        assert 'tau_maxx' in str(e), e
    else:
        raise AssertionError('a misspelled keyword was accepted')
    # but an unknown key inside env_config is tolerated: parc_rl puts its own there
    DoublePendulumEnv({'some_parc_rl_bookkeeping': object()})


def test_render_mode_is_validated():
    for bad in ('opengl', 'rgb', 'human_fast'):
        try:
            DoublePendulumEnv(render_mode=bad)
        except ValueError:
            pass
        else:
            raise AssertionError('render_mode=%r was accepted' % bad)
    assert DoublePendulumEnv().render_mode is None


def test_render_rgb_array():
    '''rgb_array must give a real frame, and a different one once the arm has moved.'''
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print('   (skipped: matplotlib not installed)')
        return
    env = DoublePendulumEnv({'reset_mode': 'hanging'}, render_mode='rgb_array')
    env.reset(seed=0)
    a = env.render()
    assert a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8, (a.shape, a.dtype)
    assert a.min() < 128 and a.max() > 200, 'frame looks blank'
    env.set_state([np.pi, 0.0], [0.0, 0.0])
    b = env.render()
    assert not np.array_equal(a, b), 'the frame did not change when the arm did'
    env.close()
    # metadata must describe what render() actually does, and track dt
    assert 'rgb_array' in DoublePendulumEnv.metadata['render_modes']
    assert DoublePendulumEnv({'dt': 0.02}).metadata['render_fps'] == 50


def test_qdt_noise_is_honoured_in_wide_resets():
    '''Regression: the hanging draw inside reset_mode=wide used q_noise for VELOCITIES.

    Invisible at the defaults, where q_noise == qdt_noise == 0.05, so nothing caught it.
    '''
    env = DoublePendulumEnv({'reset_mode': 'wide', 'hanging_frac': 1.0,
                             'q_noise': 0.001, 'qdt_noise': 5.0})
    worst = max(abs(env.reset(seed=s)[0][4:6]).max() for s in range(200))
    assert worst > 5.0, 'qdt_noise=5.0 produced |qdt| of at most %.4f' % worst
    assert max(abs(env.reset(seed=s)[0][:4] - [1, 0, 1, 0]).max()
               for s in range(50)) < 0.01, 'q_noise leaked into the angles'


def test_observation_stays_inside_its_space():
    '''Including the blow-up step, whose velocity is by definition past qdt_limit.'''
    env = DoublePendulumEnv({'reset_mode': 'wide', 'qdt_limit': 3.0, 'tau_max': 50.0,
                             'actuated': 'both', 'max_episode_steps': 400})
    rng = np.random.default_rng(0)
    terminated_at_least_once = False
    for ep in range(25):
        obs, _ = env.reset(seed=ep)
        assert env.observation_space.contains(obs), obs
        for _ in range(400):
            obs, _r, term, trunc, _i = env.step(rng.uniform(-50, 50, 2))
            assert env.observation_space.contains(obs), obs
            if term:
                terminated_at_least_once = True
            if term or trunc:
                break
    assert terminated_at_least_once, 'the blow-up path was never exercised'


if __name__ == '__main__':
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print('PASS %s' % name)
        except Exception as e:
            failed += 1
            print('FAIL %s: %s' % (name, e))
    print('\n%d passed, %d failed, %d total' % (len(fns) - failed, failed, len(fns)))
    raise SystemExit(1 if failed else 0)
