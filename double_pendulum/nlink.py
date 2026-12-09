'''Planar N-link pendulum: the dynamics of a chain of n rigid links under gravity.

`acrobot.py` writes the two-link mass matrix, Coriolis vector and gravity vector out
by hand, which is the clearest thing to do for n = 2 and impossible for general n.
This module derives the same three objects for any n from the Lagrangian, and is
checked against `acrobot.py` at n = 2 to machine precision (`test_nlink.py`).

COORDINATES
-----------
Joint angles `q` are RELATIVE, exactly as in `acrobot.py`: `q[0]` is measured from the
downward vertical and `q[i]` is measured from the previous link. The absolute angle of
link i is therefore the running sum

    theta = cumsum(q)

and `(0, 0, ..., 0)` is the chain hanging straight down while `(pi, 0, ..., 0)` is it
standing straight up. Relative angles are kept because that is what the environment,
the observation and the existing two-link code all use; the dynamics are assembled in
absolute angles, where they are far simpler, and mapped back with one constant matrix.

PROPERTIES
----------
A flat array of 4n numbers, grouped by quantity rather than by link:

    [m_0 ... m_{n-1}, l_0 ... l_{n-1}, lc_0 ... lc_{n-1}, I_0 ... I_{n-1}]

m  = link mass
l  = link length, joint to joint
lc = distance from the link's own joint to its centre of mass
I  = the link's moment of inertia about its centre of mass

At n = 2 this is `[m1, m2, l1, l2, lc1, lc2, I1, I2]` -- byte for byte the layout
`acrobot.ACROBOT_PROPERTIES` already uses, so a two-link properties array is a valid
argument to both modules and means the same thing in each.

THE EQUATIONS
-------------
With `D[i, a]` the lever arm of joint a on the centre of mass of link i,

    D[i, a] = l[a]   for a < i        (a full link between them)
              lc[i]  for a == i       (the link's own centre of mass)
              0      for a > i        (joint a is further out; it cannot move link i)

two constant matrices carry the whole geometry:

    Z = D.T @ diag(m) @ D             (n, n) -- inertial coupling
    W = D.T @ m                       (n,)   -- gravitational moment arms

and in absolute angles the manipulator equation is

    M_ab = Z_ab cos(theta_a - theta_b) + I_a [a == b]
    C_a  = sum_b Z_ab sin(theta_a - theta_b) * thetadot_b ** 2
    G_a  = g * W_a * sin(theta_a)

Only `C` is worth a comment: the velocity term is a pure square, with no
`thetadot_a * thetadot_b` cross terms, because in absolute angles the mass matrix
entry M_ab depends on `theta_a - theta_b` alone. That is the reason for assembling
here rather than in relative angles, where the same object needs the full
Christoffel sum.

Relative angles follow from `theta = T q` with `T` lower-triangular ones:

    M_q = T.T @ M @ T        C_q = T.T @ C        G_q = T.T @ G

and `M_q qddot = tau - C_q - G_q` is solved directly.
'''

import numpy as np

from double_pendulum.acrobot import GRAVITY, wrap

__all__ = ['default_properties', 'unpack', 'n_links', 'mass_matrix', 'coriolis_vector',
           'gravity_vector', 'forward_dynamics', 'rk4_step', 'energy', 'upright_energy',
           'joint_xy', 'tip_xy', 'tip_height', 'max_height']


def n_links(properties):
    '''Number of links in a properties array. Raises if the length is not a multiple of 4.'''
    p = np.asarray(properties, dtype=float).reshape(-1)
    if p.size % 4 or p.size < 4:
        raise ValueError('properties must hold 4n numbers (m, l, lc, I for each of n '
                         'links), got %d' % p.size)
    return p.size // 4


def unpack(properties):
    '''(m, l, lc, I), each of length n.'''
    p = np.asarray(properties, dtype=float).reshape(-1)
    n = n_links(p)
    return p[:n], p[n:2 * n], p[2 * n:3 * n], p[3 * n:]


def default_properties(n):
    '''The standard acrobot link repeated n times: m = 1, l = 1, lc = 0.5, I = 1.

    At n = 2 this is `acrobot.ACROBOT_PROPERTIES` exactly, so an n-link run with the
    defaults is a strict generalisation of the two-link one rather than a new plant.
    '''
    if n < 1:
        raise ValueError('n must be at least 1, got %d' % n)
    return np.concatenate([np.ones(n), np.ones(n), np.full(n, 0.5), np.ones(n)])


def _geometry(properties):
    '''The two constant matrices (Z, W) and the per-link inertia, from the properties.'''
    m, l, lc, I = unpack(properties)
    n = m.size
    D = np.zeros((n, n))
    for i in range(n):
        D[i, :i] = l[:i]
        D[i, i] = lc[i]
    Z = D.T @ (m[:, None] * D)
    W = D.T @ m
    return Z, W, I


def _tri(n):
    '''T, the lower-triangular ones that turn relative angles into absolute ones.'''
    return np.tril(np.ones((n, n)))


def mass_matrix(q, properties):
    '''M(q) in RELATIVE joint coordinates: symmetric, positive definite.'''
    q = np.asarray(q, dtype=float).reshape(-1)
    Z, _W, I = _geometry(properties)
    theta = np.cumsum(q)
    M = Z * np.cos(theta[:, None] - theta[None, :]) + np.diag(I)
    T = _tri(q.size)
    return T.T @ M @ T


def coriolis_vector(q, qdt, properties):
    '''C(q, qdot) in RELATIVE coordinates, in the ordering M a + C + G = tau.'''
    q = np.asarray(q, dtype=float).reshape(-1)
    qdt = np.asarray(qdt, dtype=float).reshape(-1)
    Z, _W, _I = _geometry(properties)
    T = _tri(q.size)
    theta = np.cumsum(q)
    thetadt = T @ qdt
    C = (Z * np.sin(theta[:, None] - theta[None, :])) @ (thetadt ** 2)
    return T.T @ C


def gravity_vector(q, properties, g=GRAVITY):
    '''G(q) = dU/dq in RELATIVE coordinates.'''
    q = np.asarray(q, dtype=float).reshape(-1)
    _Z, W, _I = _geometry(properties)
    theta = np.cumsum(q)
    return _tri(q.size).T @ (g * W * np.sin(theta))


def forward_dynamics(q, qdt, torque, properties, g=GRAVITY):
    '''Joint accelerations under the applied torques, including gravity.

    `torque` is one value per joint, in the same relative convention as `q`: a torque
    on joint i is a torque between link i-1 and link i.
    '''
    q = np.asarray(q, dtype=float).reshape(-1)
    tau = np.asarray(torque, dtype=float).reshape(-1)
    if tau.size != q.size:
        raise ValueError('torque must hold one value per joint (%d), got %d'
                         % (q.size, tau.size))
    rhs = tau - coriolis_vector(q, qdt, properties) - gravity_vector(q, properties, g)
    return np.linalg.solve(mass_matrix(q, properties), rhs)


def _deriv(state, tau, properties, g):
    n = state.size // 2
    q, qdt = state[:n], state[n:]
    return np.concatenate([qdt, forward_dynamics(q, qdt, tau, properties, g)])


def rk4_step(q, qdt, torque, properties, dt, g=GRAVITY):
    '''One RK4 step. Returns (q, qdt, qddot) with q wrapped to (-pi, pi].

    The torques are held constant across the four stages, matching `acrobot.rk4_step`
    and the zero-order hold a policy actually applies.
    '''
    q = np.asarray(q, dtype=float).reshape(-1)
    qdt = np.asarray(qdt, dtype=float).reshape(-1)
    tau = np.asarray(torque, dtype=float).reshape(-1)
    state = np.concatenate([q, qdt])
    k1 = _deriv(state, tau, properties, g)
    k2 = _deriv(state + 0.5 * dt * k1, tau, properties, g)
    k3 = _deriv(state + 0.5 * dt * k2, tau, properties, g)
    k4 = _deriv(state + dt * k3, tau, properties, g)
    out = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    n = q.size
    return wrap(out[:n]), out[n:].copy(), k1[n:].copy()


def energy(q, qdt, properties, g=GRAVITY):
    '''Total mechanical energy. Conserved exactly under zero torque.

    This is the correctness check on the whole module: an n-link chain released with no
    torque must hold its energy, and it will not if a single entry of Z, W or the
    angle bookkeeping is wrong.
    '''
    q = np.asarray(q, dtype=float).reshape(-1)
    qdt = np.asarray(qdt, dtype=float).reshape(-1)
    Z, W, I = _geometry(properties)
    theta = np.cumsum(q)
    thetadt = _tri(q.size) @ qdt
    M = Z * np.cos(theta[:, None] - theta[None, :]) + np.diag(I)
    kinetic = 0.5 * float(thetadt @ M @ thetadt)
    potential = -g * float(W @ np.cos(theta))
    return kinetic + potential


def upright_energy(properties, g=GRAVITY):
    '''Energy of the chain balanced motionless straight up -- the swing-up's target.'''
    n = n_links(properties)
    q = np.zeros(n)
    q[0] = np.pi
    return energy(q, np.zeros(n), properties, g)


def joint_xy(q, lengths):
    '''(n+1, 2) positions of the pivot and every joint out to the tip, +y up.'''
    q = np.asarray(q, dtype=float).reshape(-1)
    l = np.asarray(lengths, dtype=float).reshape(-1)
    theta = np.cumsum(q)
    x = np.concatenate([[0.0], np.cumsum(l * np.sin(theta))])
    y = np.concatenate([[0.0], np.cumsum(-l * np.cos(theta))])
    return np.stack([x, y], axis=1)


def tip_xy(q, lengths):
    '''Position of the tip relative to the pivot, with +y up.'''
    p = joint_xy(q, lengths)[-1]
    return float(p[0]), float(p[1])


def tip_height(q, lengths):
    '''Height of the tip above the pivot: -sum(l) hanging, +sum(l) inverted.'''
    return tip_xy(q, lengths)[1]


def max_height(lengths):
    '''The reach of the chain: the tip height when it is straight up.'''
    return float(np.sum(np.asarray(lengths, dtype=float)))
