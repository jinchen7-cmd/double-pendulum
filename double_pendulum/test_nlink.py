'''Tests for the N-link pendulum.

    python double_pendulum/test_nlink.py            # no pytest needed
    pytest double_pendulum/test_nlink.py

Two of these carry the module. `test_matches_acrobot_at_two_links` is the one that makes
the generalisation safe: the hand-written two-link mass matrix, Coriolis vector and
gravity vector in `acrobot.py` are the reference, and the general-n assembly has to
reproduce all three to float64 rounding over randomised masses, lengths, centres of mass,
inertias and gravity -- not just at the default link, where a dozen wrong formulas would
still agree by symmetry.

`test_energy_is_conserved` is the only check available past n = 2, where there is no
reference to compare against. It is backed by `test_integrator_is_fourth_order`, which
separates the two ways conservation can fail: wrong equations, or a step size too loose
for a chain that gets stiffer with every link.
'''
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from double_pendulum import acrobot as A                             # noqa: E402
from double_pendulum import nlink as N                               # noqa: E402
from double_pendulum.env import DoublePendulumEnv                    # noqa: E402
from double_pendulum.npendulum import (NPendulumEnv, nlink_reward,   # noqa: E402
                                        recommended_dt, resolve_actuated)
from double_pendulum.reward import acrobot_reward                    # noqa: E402


def test_default_properties_match_the_acrobot():
    assert np.array_equal(N.default_properties(2), A.ACROBOT_PROPERTIES)
    m, l, lc, I = N.unpack(N.default_properties(3))
    for arr, want in ((m, 1.0), (l, 1.0), (lc, 0.5), (I, 1.0)):
        assert arr.size == 3 and np.allclose(arr, want), arr


def test_matches_acrobot_at_two_links():
    '''The general-n assembly against the hand-written two-link one, randomised.'''
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(2000):
        q = rng.uniform(-np.pi, np.pi, 2)
        qdt = rng.normal(0.0, 3.0, 2)
        tau = rng.normal(0.0, 2.0, 2)
        g = float(rng.uniform(1.0, 20.0))
        p = np.concatenate([rng.uniform(.2, 3, 2), rng.uniform(.3, 2, 2),
                            rng.uniform(.1, 1, 2), rng.uniform(.2, 3, 2)])

        H11, H12, H21, H22, h = A.inertia_terms(q[1], p)
        ref_M = np.array([[H11, H12], [H21, H22]])
        ref_C = np.array(A.coriolis_terms(qdt[0], qdt[1], h))
        ref_G = np.array(A.gravity_terms(q[0], q[1], p, g))
        ref_a = np.array(A.forward_dynamics(q[0], q[1], qdt[0], qdt[1],
                                            tau[0], tau[1], p, g))
        worst = max(worst,
                    np.abs(N.mass_matrix(q, p) - ref_M).max(),
                    np.abs(N.coriolis_vector(q, qdt, p) - ref_C).max(),
                    np.abs(N.gravity_vector(q, p, g) - ref_G).max(),
                    np.abs(N.forward_dynamics(q, qdt, tau, p, g) - ref_a).max(),
                    abs(A.energy(q, qdt, p, g) - N.energy(q, qdt, p, g)))
        qa, da, _ = A.rk4_step(q, qdt, tuple(tau), p, 0.01, g)
        qb, db, _ = N.rk4_step(q, qdt, tau, p, 0.01, g)
        worst = max(worst, np.abs(qa - qb).max(), np.abs(da - db).max())
    assert worst < 1e-10, 'general-n disagrees with acrobot.py by %.3e' % worst


def test_single_link_matches_the_analytic_pendulum():
    P = N.default_properties(1)
    m, _l, lc, I = N.unpack(P)
    I_pivot = float(I[0] + m[0] * lc[0] ** 2)
    for q0 in np.linspace(-3.0, 3.0, 41):
        got = float(N.forward_dynamics([q0], [0.0], [0.0], P, 9.8)[0])
        want = -m[0] * 9.8 * lc[0] * np.sin(q0) / I_pivot
        assert abs(got - want) < 1e-12, (q0, got, want)


def test_energy_is_conserved():
    '''Unforced, at the step size each chain length is meant to be run at.'''
    for n in range(1, 7):
        P = N.default_properties(n)
        rng = np.random.default_rng(7)
        q = rng.uniform(-2.5, 2.5, n)
        qdt = rng.uniform(-1.0, 1.0, n)
        dt = recommended_dt(n)
        e0 = N.energy(q, qdt, P, 9.8)
        worst = 0.0
        for _ in range(int(round(2.0 / dt))):
            q, qdt, _ = N.rk4_step(q, qdt, np.zeros(n), P, dt, 9.8)
            worst = max(worst, abs(N.energy(q, qdt, P, 9.8) - e0))
        assert worst < 1e-5, 'n=%d drifted %.3e at dt=%g' % (n, worst, dt)


def test_integrator_is_fourth_order():
    '''Halving dt must cut the drift by roughly 16x, or the equations are wrong.'''
    def drift(n, dt):
        P = N.default_properties(n)
        rng = np.random.default_rng(7)
        q = rng.uniform(-2.0, 2.0, n)
        qdt = rng.uniform(-1.0, 1.0, n)
        e0 = N.energy(q, qdt, P, 9.8)
        worst = 0.0
        for _ in range(int(round(2.0 / dt))):
            q, qdt, _ = N.rk4_step(q, qdt, np.zeros(n), P, dt, 9.8)
            worst = max(worst, abs(N.energy(q, qdt, P, 9.8) - e0))
        return worst
    for n in (2, 3, 4):
        ratio = drift(n, 0.004) / max(drift(n, 0.002), 1e-18)
        assert 6.0 < ratio < 40.0, 'n=%d: halving dt changed drift %.1fx, want ~16x' % (n, ratio)


def test_upright_energy_is_the_top():
    for n in (1, 2, 4):
        P = N.default_properties(n)
        top = N.upright_energy(P, 9.8)
        rng = np.random.default_rng(1)
        for _ in range(200):
            q = rng.uniform(-np.pi, np.pi, n)
            assert N.energy(q, np.zeros(n), P, 9.8) <= top + 1e-9


def test_tip_geometry():
    for n in (1, 3, 5):
        P = N.default_properties(n)
        _m, l, _lc, _I = N.unpack(P)
        assert abs(N.tip_height(np.zeros(n), l) + l.sum()) < 1e-12
        up = np.zeros(n); up[0] = np.pi
        assert abs(N.tip_height(up, l) - l.sum()) < 1e-12
        assert N.joint_xy(np.zeros(n), l).shape == (n + 1, 2)


def test_reward_matches_acrobot_reward_at_two_links():
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(2000):
        z = rng.normal(0.0, 1.0, 6)
        u = rng.normal(0.0, 1.0, 2)
        worst = max(worst, abs(acrobot_reward(z, u, l1=1.0, l2=1.0)
                               - nlink_reward(z, u, [1.0, 1.0])))
    assert worst == 0.0, 'reward differs by %.3e' % worst


def test_reward_is_bounded_and_oriented():
    for n in (1, 2, 4):
        l = np.ones(n)
        hang = np.concatenate([np.tile([1.0, 0.0], n), np.zeros(n)])
        up = np.concatenate([[-1.0, 0.0], np.tile([1.0, 0.0], n - 1), np.zeros(n)])
        assert abs(nlink_reward(hang, np.zeros(n), l)) < 1e-12
        assert abs(nlink_reward(up, np.zeros(n), l) - 1.0) < 1e-12
        rng = np.random.default_rng(2)
        for _ in range(300):
            q = rng.uniform(-np.pi, np.pi, n)
            z = np.empty(3 * n)
            z[0:2 * n:2] = np.cos(q); z[1:2 * n:2] = np.sin(q)
            z[2 * n:] = rng.normal(0, 3, n)
            r = nlink_reward(z, rng.normal(0, 1, n), l)
            assert 0.0 <= r <= 1.0, r


def test_env_reproduces_the_double_pendulum():
    '''At n = 2 the general environment must BE DoublePendulumEnv, step for step.'''
    for mode, act in (('wide', 'both'), ('hanging', 'both'),
                      ('wide', 'elbow'), ('wide', 'shoulder')):
        a = DoublePendulumEnv({'reset_mode': mode, 'actuated': act})
        b = NPendulumEnv({'reset_mode': mode, 'actuated': act, 'n_links': 2})
        assert a.observation_space.shape == b.observation_space.shape
        assert a.action_space.shape == b.action_space.shape
        oa, _ = a.reset(seed=11)
        ob, _ = b.reset(seed=11)
        worst = np.abs(oa - ob).max()
        rng = np.random.default_rng(3)
        for _ in range(300):
            u = rng.uniform(-1.0, 1.0, a.act_dim)
            o1, r1, t1, c1, _i1 = a.step(u)
            o2, r2, t2, c2, _i2 = b.step(u)
            worst = max(worst, np.abs(o1 - o2).max(), abs(r1 - r2))
            assert t1 == t2 and c1 == c2
            if t1 or c1:
                break
        assert worst < 1e-12, '%s/%s diverged by %.3e' % (mode, act, worst)


def test_spaces_scale_with_n():
    for n in (1, 2, 3, 7):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            e = NPendulumEnv(n_links=n, dt=recommended_dt(n))
        assert e.observation_space.shape == (3 * n,)
        assert e.action_space.shape == (n,)
        obs, _ = e.reset(seed=0)
        assert e.observation_space.contains(obs)
        obs, _r, _t, _c, _i = e.step(np.zeros(n))
        assert e.observation_space.contains(obs)


def test_actuation_patterns():
    assert resolve_actuated('all', 4) == (0, 1, 2, 3)
    assert resolve_actuated('tip', 4) == (3,)
    assert resolve_actuated('base', 4) == (0,)
    assert resolve_actuated([2, 0], 4) == (0, 2)
    assert resolve_actuated([-1], 4) == (3,)
    assert resolve_actuated('both', 2) == (0, 1)
    assert resolve_actuated('elbow', 2) == (1,)
    for bad, n in (('elbow', 3), ('nonsense', 3), ([9], 3), ([], 3)):
        try:
            resolve_actuated(bad, n)
        except ValueError:
            continue
        raise AssertionError('resolve_actuated(%r, %d) should have raised' % (bad, n))


def test_underactuated_action_dimension():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = NPendulumEnv(n_links=5, actuated='tip', dt=recommended_dt(5))
    assert e.action_space.shape == (1,)
    e.reset(seed=0)
    e.step([0.4])
    try:
        e.step([0.4, 0.1])
    except ValueError:
        return
    raise AssertionError('a wrong-sized action should have raised')


def test_unknown_keyword_argument_is_refused():
    try:
        NPendulumEnv(n_linkss=3)
    except TypeError:
        return
    raise AssertionError('a misspelled keyword should have raised')


def test_properties_and_n_links_must_agree():
    try:
        NPendulumEnv(n_links=3, properties=N.default_properties(4))
    except ValueError:
        pass
    else:
        raise AssertionError('mismatched n_links and properties should have raised')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = NPendulumEnv(properties=N.default_properties(4))
    assert e.n == 4 and e.action_space.shape == (4,)


def test_loose_dt_warns_for_a_long_chain():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        NPendulumEnv(n_links=6, dt=0.01)
    assert any(issubclass(x.category, RuntimeWarning) for x in w), 'no dt warning'
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        NPendulumEnv(n_links=2, dt=0.01)
    assert not [x for x in w if issubclass(x.category, RuntimeWarning)], \
        'two links at dt=0.01 should not warn'


def test_state_round_trips_through_the_observation():
    for n in (1, 3, 5):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            e = NPendulumEnv(n_links=n, dt=recommended_dt(n))
        rng = np.random.default_rng(4)
        q = rng.uniform(-np.pi, np.pi, n)
        qdt = rng.normal(0.0, 2.0, n)
        z = e.set_state(q, qdt)
        q2, d2 = e.state_from_obs(z)
        assert np.abs(A.wrap(q - q2)).max() < 1e-12
        assert np.abs(qdt - d2).max() < 1e-12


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
