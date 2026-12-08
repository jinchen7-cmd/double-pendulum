# Submitting this to the Gymnasium third-party environment list

Gymnasium does not accept new environments into its core package, and there is nothing to
"upload". Farama lists community environments in its documentation, by pull request,
after the package is public.

## 1. Publish the repository (this alone is enough for others to use it)

Push this directory to a public GitHub repository. It already contains what the Farama
template asks for: the environment package, a `pyproject.toml` so `pip install` works, a
README with an install command and a runnable `gym.make()` example, a license, and CI that
runs the tests and Gymnasium's own `check_env` on every id.

Verified before publishing, by a clean install into an empty virtualenv:

    gymnasium 1.4.0, numpy 2.4.6     install emits no warnings
    23 / 23 tests pass
    check_env passes on all four ids
    python -m build                  sdist + wheel, both carrying LICENSE and model.xml

Optionally publish to PyPI as well. It is NOT required for the listing:

    pip install build twine
    python -m build
    twine upload --repository testpypi dist/*    # rehearse here first
    twine upload dist/*                          # irreversible: a version is never reused

## 2. Contact Farama on Discord first

The doc page asks you to reach out on Discord before opening the PR; the invite is linked
at the top of the third-party page. Describe what the environment adds. Write what is
actually true of it -- a listing that promises behaviour the code does not have is worse
than no listing:

> I have published a continuous-torque planar double pendulum for Gymnasium. It exposes
> four ids from one implementation: a fully actuated version with a torque at each joint,
> and the underactuated acrobot and pendubot special cases. The reward is a continuous
> shaped function of the observation (tip height, effort, joint speed) with no success
> threshold, and the reset distribution is configurable -- a textbook hanging start, or
> exploring starts over the whole state space. Dynamics are RK4 with unforced energy drift
> of 1.5e-6 over 10 s, pinned by the test suite, and the package depends only on numpy and
> gymnasium. I would like to submit it to the third-party environment directory.

Adjust it if you change the environment. In particular it does NOT have a "balance upright
for N seconds" success criterion; do not claim one.

## 3. Open the documentation pull request

The file is

    docs/environments/third_party_environments.md

in https://github.com/Farama-Foundation/Gymnasium. Its own instructions, in an HTML
comment near the top, are: follow the template, keep entries alphabetically sorted within
a category, pick the category yourself, and name the PR `Add external environment X`.

The category is **`### Other`** -- it is where general-purpose benchmark and debugging
environments live (Buffalo-Gym, CARL, gymnax, matrix-mdp), rather than `### Robotics
environments`, which is for autonomous robots. Sorting there is case-insensitive, so the
entry goes immediately **after `gym-cellular-automata` and before `Gym-Gridworlds`**.

Insert exactly this, substituting your GitHub user in both URLs if it is not `jinchen7-cmd`:

```markdown
- [gym-double-pendulum: Fully actuated and underactuated planar double pendulum](https://github.com/jinchen7-cmd/gym-double-pendulum)

  ![Gymnasium version dependency](https://img.shields.io/badge/Gymnasium-%3E%3D0.28-blue)
  ![GitHub stars](https://img.shields.io/github/stars/jinchen7-cmd/gym-double-pendulum)

  A planar double pendulum under gravity with a configurable set of actuated joints,
  giving four environments from one implementation: a fully actuated arm with a
  continuous torque at each joint, and the classic underactuated acrobot (elbow only) and
  pendubot (shoulder only). Dynamics are integrated with RK4 and checked by unforced
  energy conservation, which the test suite pins at a drift of 1.5e-6 over 10 s. The reset
  distribution is selectable between a textbook hanging start and exploring starts over
  the whole state space, and the package depends only on numpy and gymnasium.
```

Then open the PR with the title `Add external environment gym-double-pendulum`. Farama
reviews and merges it.
