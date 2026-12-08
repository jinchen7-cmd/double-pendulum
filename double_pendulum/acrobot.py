'''Acrobot: a double pendulum in a vertical plane, actuated at the elbow only.

The plant is the classic underactuated swing-up benchmark (Spong, "Swing up control of the
acrobot", 1994; Sutton & Barto 1998). Two links hang from a fixed pivot; a torque may be
applied at the joint BETWEEN them, and none at all at the pivot. The task is to swing the
tip above the pivot, which cannot be done by pushing directly -- the torque available is
far smaller than the gravitational torque, so the controller has to pump energy in over
several swings and then catch the arm at the top.

SELF-CONTAINED
--------------
This package depends on nothing else in the repository. A two-link arm and a double
pendulum are the same mechanism -- they differ only in whether gravity acts in the plane of
motion -- so the mass matrix H(q2) and the Coriolis/centrifugal terms C(q, qdot) below are
the standard ones and coincide with those in `tracking_arm/arm.py`, which carries them in a
form checked element-by-element against the published MATLAB of Zhai et al. They are
written out here rather than imported, so this environment stands alone and can be moved or
published without dragging another task's code with it. `test_acrobot.py` checks them
against that other copy WHEN IT HAPPENS TO BE PRESENT, and skips the check otherwise, so
the duplication cannot silently drift while costing no dependency.

Gravity enters as a generalised force, so the equations of motion are

    H(q2) qddot + C(q, qdot) + G(q) = (tau1, tau2),    tau1 = 0 for the acrobot

CONVENTION
----------
q1 is measured from the DOWNWARD vertical and q2 is relative to link 1, which is the
standard acrobot convention and differs from tracking_arm's (that one measures q1 from +x,
because its arm lies flat and there is no vertical to refer to). Concretely:

    q = (0, 0)        hanging straight down, at rest -- the start state
    q = (pi, 0)       balanced straight up        -- the goal

    tip x =  l1 sin(q1) + l2 sin(q1 + q2)
    tip y = -l1 cos(q1) - l2 cos(q1 + q2)        y = +(l1 + l2) when fully inverted

H and C depend only on the RELATIVE angle q2 and the velocities, so the change of
convention does not touch them -- only G, which is written here.

INTEGRATOR
----------
RK4. The acrobot is chaotic and Euler injects energy: under it an unforced pendulum spins
up on its own, which would hand the controller free energy the real system does not
supply, and would teach any learned model dynamics that are not the plant's. Measured over
10 s from a large-amplitude chaotic start at dt = 0.01, energy drift is

    1.5e-6     RK4                     (pinned by test_acrobot.py)
    7.4e-1     semi-implicit Euler
    7.3e+0     explicit Euler

so RK4 is six to seven orders of magnitude better than either.
'''
import numpy as np

#: m1, m2, l1, l2, lc1, lc2, I1, I2 -- the acrobot of Sutton & Barto / Gym's Acrobot-v1,
#: so published results are directly comparable.
ACROBOT_PROPERTIES = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0])

#: Standard gravity used by that same literature (9.8, not 9.81).
GRAVITY = 9.8

#: Height of the tip above the pivot when fully inverted, l1 + l2.
MAX_HEIGHT = float(ACROBOT_PROPERTIES[2] + ACROBOT_PROPERTIES[3])


def unpack(properties):
    '''m1, m2, l1, l2, lc1, lc2, I1, I2'''
    p = np.asarray(properties, dtype=float).reshape(-1)
    if p.size != 8:
        raise ValueError('properties must hold 8 numbers (m1,m2,l1,l2,lc1,lc2,I1,I2), got %d'
                         % p.size)
    return tuple(p)


def inertia_terms(q2, properties):
    '''Mass-matrix entries H11, H12, H21, H22 and the coupling h. Functions of q2 alone.

    Independent of where q1 is measured from, which is why the acrobot and the flat
    two-link arm share them unchanged.
    '''
    m1, m2, l1, l2, lc1, lc2, I1, I2 = unpack(properties)
    cos_q2 = np.cos(q2)
    H11 = m1 * lc1 ** 2 + I1 + m2 * (l1 ** 2 + lc2 ** 2 + 2 * l1 * lc2 * cos_q2) + I2
    H12 = m2 * l1 * lc2 * cos_q2 + m2 * lc2 ** 2 + I2
    H21 = H12
    H22 = m2 * lc2 ** 2 + I2
    h = m2 * l1 * lc2 * np.sin(q2)
    return H11, H12, H21, H22, h


def coriolis_terms(qdt1, qdt2, h):
    '''The velocity-dependent terms C(q, qdot), in the ordering H a + C + G = tau.'''
    C1 = -h * qdt2 * qdt1 - h * (qdt1 + qdt2) * qdt2
    C2 = h * qdt1 * qdt1
    return C1, C2


def gravity_terms(q1, q2, properties, g=GRAVITY):
    '''The gravity vector G = dU/dq, for U = -g * sum(m_i * height of its centre of mass).

    U = -g [ m1 lc1 cos q1 + m2 ( l1 cos q1 + lc2 cos(q1 + q2) ) ]
    '''
    m1, m2, l1, l2, lc1, lc2, I1, I2 = unpack(properties)
    s1, s12 = np.sin(q1), np.sin(q1 + q2)
    G1 = g * ((m1 * lc1 + m2 * l1) * s1 + m2 * lc2 * s12)
    G2 = g * m2 * lc2 * s12
    return G1, G2


def forward_dynamics(q1, q2, qdt1, qdt2, tau1, tau2, properties, g=GRAVITY):
    '''Joint accelerations under the applied torques, including gravity.

    Solves H a = tau - C - G directly rather than calling arm.forward_dynamics, so the
    gravity term is visible here instead of smuggled in as a fake torque.
    '''
    H11, H12, H21, H22, h = inertia_terms(q2, properties)
    C1, C2 = coriolis_terms(qdt1, qdt2, h)
    G1, G2 = gravity_terms(q1, q2, properties, g)

    b1 = tau1 - C1 - G1
    b2 = tau2 - C2 - G2
    det = H11 * H22 - H12 * H21          # > 0 for any physical arm
    a1 = (H22 * b1 - H12 * b2) / det
    a2 = (H11 * b2 - H21 * b1) / det
    return a1, a2


def as_torque_pair(torque):
    '''Normalise a torque argument to (tau_shoulder, tau_elbow).

    A scalar means the acrobot: torque at the ELBOW, none at the shoulder. That is the
    historical signature and the convention the underactuated task uses, so it is kept --
    but it is implicit, and an implicit zero is exactly the kind of thing that silently
    halves a fully-actuated plant. A length-2 sequence is therefore the explicit form and
    the one the environment always passes.
    '''
    t = np.atleast_1d(np.asarray(torque, dtype=float)).reshape(-1)
    if t.size == 1:
        return 0.0, float(t[0])
    if t.size == 2:
        return float(t[0]), float(t[1])
    raise ValueError('torque must be a scalar (elbow only) or a pair, got size %d' % t.size)


def _deriv(state, tau1, tau2, properties, g):
    '''d/dt (q1, q2, dq1, dq2) under torques at the shoulder and the elbow.'''
    q1, q2, qdt1, qdt2 = state
    a1, a2 = forward_dynamics(q1, q2, qdt1, qdt2, tau1, tau2, properties, g)
    return np.array([qdt1, qdt2, a1, a2])


def rk4_step(q, qdt, torque, properties, dt, g=GRAVITY):
    '''One RK4 step. Returns (q, qdt, qddot) with q wrapped to (-pi, pi].

    `torque` is (tau_shoulder, tau_elbow), or a scalar meaning elbow-only -- see
    `as_torque_pair`. The torques are held constant across the four RK4 stages, which is
    correct for a zero-order-hold controller: the policy emits one action per dt and the
    plant really does see a constant torque over that interval.
    '''
    tau1, tau2 = as_torque_pair(torque)
    state = np.array([q[0], q[1], qdt[0], qdt[1]], dtype=float)
    k1 = _deriv(state, tau1, tau2, properties, g)
    k2 = _deriv(state + 0.5 * dt * k1, tau1, tau2, properties, g)
    k3 = _deriv(state + 0.5 * dt * k2, tau1, tau2, properties, g)
    k4 = _deriv(state + dt * k3, tau1, tau2, properties, g)
    out = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    q_new = wrap(out[:2])
    qdt_new = out[2:].copy()
    return q_new, qdt_new, k1[2:].copy()


def wrap(angles):
    '''Angles folded into (-pi, pi]. The joints have no stops, so q is only ever an angle.'''
    return (np.asarray(angles, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def tip_xy(q1, q2, l1, l2):
    '''Position of the tip relative to the pivot, with +y up.'''
    x = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)
    y = -l1 * np.cos(q1) - l2 * np.cos(q1 + q2)
    return x, y


def tip_height(q1, q2, l1, l2):
    '''Height of the tip above the pivot: -(l1 + l2) hanging, +(l1 + l2) inverted.'''
    return -l1 * np.cos(q1) - l2 * np.cos(q1 + q2)


def energy(q, qdt, properties, g=GRAVITY):
    '''Total mechanical energy. Conserved exactly when the elbow torque is zero.

    Used as the correctness check on the dynamics (test_acrobot.py) and as the natural
    coordinate for reading a swing-up: pumping energy in is what the controller must do.
    '''
    m1, m2, l1, l2, lc1, lc2, I1, I2 = unpack(properties)
    q1, q2 = float(q[0]), float(q[1])
    d1, d2 = float(qdt[0]), float(qdt[1])
    H11, H12, H21, H22, _h = inertia_terms(q2, properties)
    kinetic = 0.5 * (H11 * d1 * d1 + 2.0 * H12 * d1 * d2 + H22 * d2 * d2)
    potential = -g * (m1 * lc1 * np.cos(q1) + m2 * (l1 * np.cos(q1) + lc2 * np.cos(q1 + q2)))
    return float(kinetic + potential)


def upright_energy(properties, g=GRAVITY):
    '''Energy of the arm balanced motionless at the top -- the swing-up's energy target.'''
    return energy(np.array([np.pi, 0.0]), np.zeros(2), properties, g)
