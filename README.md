# gym-double-pendulum

A planar double pendulum under gravity, as a Gymnasium environment, with a configurable
set of actuated joints. Needs only `numpy` and `gymnasium`.

![the arm swung up and balanced](docs/swing.gif)

*The fully actuated arm driven to the upright and held there. This is a hand-written PD
controller with the torque limit raised to 40 N m -- NOT a learned policy, and not the
default `tau_max = 1.0`, which is far too weak to lift the arm directly. It is here to
show the plant and the goal, and it is the bar an RL result has to clear.*

![two runs 0.001 rad apart, separating](docs/divergence.gif)

*The same simulator twice, released 0.001 rad apart with no torque at all: left
unperturbed, right perturbed. They track each other for a few seconds and then separate
completely. The divergence is the plant itself, not a model of it, which is why a learned
model of this system has a short honest horizon however much data it is given.*

## Install

```bash
pip install gym-double-pendulum                        # once published to PyPI
pip install git+https://github.com/jinchen7-cmd/gym-double-pendulum.git            # from source
pip install "gym-double-pendulum[all]"                 # plus the optional renderers
```

## Quickstart

```python
import gymnasium as gym
import double_pendulum                     # registers the ids

env = gym.make("DoublePendulum-v0")        # 2 torques: shoulder and elbow
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([0.5, -0.5])
```

## Rendering

```python
env = gym.make("DoublePendulum-v0", render_mode="rgb_array")
env.reset(seed=0)
frame = env.render()                       # (460, 460, 3) uint8
```

`render_modes` are `rgb_array` and `human`. Rendering needs matplotlib, which is an
optional dependency: `pip install "gym-double-pendulum[render]"`. The arm is drawn by the same function
that draws the figures in this README, so what `render()` returns cannot drift away from
them.

Any environment parameter can be passed at `gym.make`, overriding the id's own setting:

```python
gym.make("DoublePendulum-v0", tau_max=2.0, reset_mode="hanging", dt=0.02)
```

A misspelled keyword raises `TypeError` rather than silently leaving the default in place.
The whole set is in `double_pendulum.DEFAULTS`.

**The `import double_pendulum` line is required**, and importing it is what registers the
ids. The package also declares a `gymnasium.envs` entry point, which made the ids appear
with no import at all on Gymnasium <= 0.29; Gymnasium 1.x removed that plugin loader, so
do not rely on it.

## Environments

| id | actuated | action | task |
|---|---|---|---|
| `DoublePendulum-v0` | both joints | `(2,)` | swing-up, exploring starts |
| `DoublePendulumSwingup-v0` | both joints | `(2,)` | swing-up from hanging at rest |
| `Acrobot-continuous-v0` | elbow only | `(1,)` | the classic underactuated acrobot |
| `Pendubot-continuous-v0` | shoulder only | `(1,)` | underactuated the other way |

```
observation (6)   [cos q1, sin q1, cos q2, sin q2, dq1, dq2]
action            one torque per actuated joint, clipped to +/- tau_max
reward            upright * small_control * small_velocity, in [0, 1]
```

`q1` is measured from the downward vertical and `q2` is relative to link 1, so `(0, 0)` is
hanging at rest and `(pi, 0)` is balanced upright. Angles are carried as `(cos, sin)` pairs
because the joints have no stops.

## More than two links

The chain length is a parameter. `NPendulumEnv` is the same plant generalised to n links,
and at n = 2 it reproduces `DoublePendulumEnv` step for step -- the test suite pins the
dynamics against the hand-written two-link ones to 1e-13 over randomised masses, lengths,
centres of mass, inertias and gravity.

```python
env = gym.make("NPendulum-v0", n_links=5)         # five links, every joint driven

from double_pendulum import NPendulumEnv
env = NPendulumEnv(n_links=5, actuated="tip")     # only the outermost joint
env = NPendulumEnv(n_links=4, actuated=[0, 2])    # joints 0 and 2
```

The observation is `3n` -- `cos`/`sin` per joint, then the joint velocities -- and the
action is one torque per actuated joint. `properties` generalises to `4n` as
`[m..., l..., lc..., I...]`, which at n = 2 is the `[m1, m2, l1, l2, lc1, lc2, I1, I2]`
above unchanged.

**The step size is not the two-link one.** Unforced energy drift over 10 s at
`dt = 0.01` grows with every link -- `9.9e-08` at n = 2, `1.1e-04` at n = 4, `1.8e-02` at
n = 7 -- so `dt` defaults to `recommended_dt(n)` and an explicit looser value warns. The
equations are not the problem: halving `dt` cuts the drift about 16x, as a fourth-order
integrator should.

## Dynamics

`H(q2) qddot + C(q, qdot) + G(q) = tau`, integrated with RK4. The implementation is checked
by unforced energy conservation. Drift over 10 s at `dt = 0.01`, from a large-amplitude
chaotic start, is **1.5e-6** under RK4, against **7.4e-1** under semi-implicit Euler and
**7.3e+0** under explicit Euler. Euler injects energy into a pendulum, which on a swing-up
task hands the controller work the real system never supplies.

Parameters are the standard acrobot's (`m = 1`, `l = 1`, `lc = 0.5`, `I = 1`, `g = 9.8`),
so results are comparable with the literature.

## A note on the default reset distribution

`DoublePendulum-v0` uses **exploring starts**: angles uniform over the circle, velocities
uniform on `U(-2, 2)`, with a quarter of resets at the true hanging start. This is not the
textbook task. It is the default because a random-torque policy from the hanging start
explores essentially nothing on this plant -- measured over 8000 steps the tip height stays
within `[-1.00, -0.99]` and never once rises above the pivot, even with two actuators or a
4x stronger one.

If you want the textbook swing-up, use `DoublePendulumSwingup-v0`. A score from the
exploring-starts version is not a swing-up result and should not be reported as one.
Run `python -m double_pendulum.calibrate` to reproduce the measurement.

## Tests

```bash
python -m double_pendulum.test_acrobot      # 29 tests, no pytest required
python -m double_pendulum.test_nlink        # 17 more, for the N-link chain
```

The load-bearing one is unforced energy conservation: it is the check that the mass
matrix, the Coriolis terms and the gravity vector all agree. Nearly every other property
here would still hold with a sign error in gravity.
