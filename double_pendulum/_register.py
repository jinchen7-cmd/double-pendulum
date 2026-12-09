'''Make this environment reachable from a parc_rl config without editing parc_rl.

parc_rl resolves the three things a config names by `getattr` on one of its own modules:

    real_env.class        -> getattr(parc_rl.registry, name)
    rew_model.config.name -> getattr(parc_rl.reward_fns, name)
    parc.callbacks        -> getattr(parc_rl.dynamics_callbacks, name)

So a new environment normally means a new import line in `parc_rl/registry.py`. Nothing in
`parc_rl/` is modified here; the three attributes are installed at run time instead, by
`register()`, which `double_pendulum/__init__.py` calls on import.

"In any process" is the whole difficulty. The trial process is easy: the launcher imports
`double_pendulum` before handing over to pbt_dyna. The RLlib ROLLOUT WORKERS are separate
processes that import parc_rl on their own and never hear of this package, and they are
the ones that build the real environment.

`WorkerRegistrar` closes that gap. The launcher drops one into `real_env_config`, which
parc_rl ships verbatim into each worker's env config. Unpickling it there calls
`register()` before the worker can reach `init_real_env`, because the config dict is fully
deserialised before the environment is constructed from it. `__reduce__` names the
module-level function `_register_and_build`, so this works whether cloudpickle sends the
class by reference or by value.

This is `tracking_arm/_register.py` with three names changed, and deliberately so: the
mechanism is subtle, it is already load-bearing for a published arm, and a second
environment is not a reason to invent a second version of it.
'''


def register():
    '''Install the env class, the reward function and the state projection into parc_rl.

    Idempotent, and it never replaces an attribute parc_rl already defines itself -- if a
    future parc_rl ships its own `AcrobotEnv`, that one wins and this raises, rather than
    silently shadowing it.
    '''
    from parc_rl import dynamics_callbacks, registry, reward_fns

    from double_pendulum.callbacks import project_acrobot
    from double_pendulum.env import AcrobotEnv, DoublePendulumEnv
    from double_pendulum.npendulum import NPendulumEnv, nlink_reward
    from double_pendulum.reward import acrobot_reward

    installed = []
    for module, name, value in ((registry, 'DoublePendulumEnv', DoublePendulumEnv),
                                (registry, 'AcrobotEnv', AcrobotEnv),
                                (registry, 'NPendulumEnv', NPendulumEnv),
                                (reward_fns, 'acrobot_reward', acrobot_reward),
                                (reward_fns, 'nlink_reward', nlink_reward),
                                (dynamics_callbacks, 'project_acrobot', project_acrobot)):
        existing = getattr(module, name, None)
        if existing is not None and existing is not value:
            raise RuntimeError(
                '%s.%s already exists and is not ours; refusing to shadow it'
                % (module.__name__, name))
        setattr(module, name, value)
        installed.append('%s.%s' % (module.__name__, name))
    return installed


def _register_and_build():
    register()
    return WorkerRegistrar()


class WorkerRegistrar:
    '''A marker that registers this package wherever it is unpickled.

    Carried in `real_env_config`; harmless to the environment, which ignores config keys
    it does not know.
    '''

    def __reduce__(self):
        return (_register_and_build, ())

    def __repr__(self):
        return 'WorkerRegistrar()'


#: Gymnasium ids this package registers, and the env config each one means.
#: Two ids, not one, because the reset distribution IS the difference between the
#: textbook benchmark and the version this repo trains on -- see env.py. Keeping them as
#: separate ids means nobody picks the wrong one by forgetting a kwarg.
GYM_IDS = {
    # fully actuated: two torques, one per joint
    'DoublePendulum-v0': {'reset_mode': 'wide', 'actuated': 'both'},
    'DoublePendulumSwingup-v0': {'reset_mode': 'hanging', 'actuated': 'both'},
    # the underactuated classics, one torque each
    'Acrobot-continuous-v0': {'reset_mode': 'hanging', 'actuated': 'elbow'},
    'Pendubot-continuous-v0': {'reset_mode': 'hanging', 'actuated': 'shoulder'},
}


#: The N-link ids. The chain length is a KEYWORD, not part of the id:
#:
#:     gym.make('NPendulum-v0')                # 3 links, the id's own default
#:     gym.make('NPendulum-v0', n_links=7)     # 7 links
#:
#: Baking the number into the name would only ever cover the lengths somebody thought to
#: enumerate, and the point of this environment is that the caller picks. Three is the
#: id's default because two links already have four ids of their own above.
#:
#: No `dt` here on purpose -- NPendulumEnv resolves dt=None to recommended_dt(n_links), so
#: changing n at the gym.make call also moves the step size to match it.
NPENDULUM_IDS = {
    'NPendulum-v0': {'n_links': 3, 'actuated': 'all', 'reset_mode': 'wide'},
    'NPendulumSwingup-v0': {'n_links': 3, 'actuated': 'all', 'reset_mode': 'hanging'},
}

#: id table -> the class that serves it.
_ID_TABLES = ((GYM_IDS, 'double_pendulum.env:DoublePendulumEnv'),
              (NPENDULUM_IDS, 'double_pendulum.npendulum:NPendulumEnv'))


def register_gym(max_episode_steps=1000):
    '''Register the ids above with Gymnasium, so `gym.make(...)` works.

    Separate from `register()`, which installs the env into parc_rl: a config-driven
    parc_rl run never calls gym.make, and an outside user of this environment never needs
    parc_rl. Idempotent -- re-registering an existing id is skipped rather than raising,
    so importing this package twice in one process is safe.
    '''
    from gymnasium.envs.registration import register as gym_register, registry

    done = []
    for table, entry_point in _ID_TABLES:
      for env_id, cfg in table.items():
        if env_id in registry:
            continue
        gym_register(
            id=env_id,
            entry_point=entry_point,
            kwargs={'env_config': dict(cfg)},
            # Gymnasium applies its own TimeLimit on top; the env also truncates itself at
            # max_episode_steps, so the two must agree or the shorter one silently wins.
            max_episode_steps=max_episode_steps,
            order_enforce=True,
        )
        done.append(env_id)
    return done
