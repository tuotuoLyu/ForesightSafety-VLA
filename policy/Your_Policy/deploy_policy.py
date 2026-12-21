def encode_obs(observation):
    obs = observation
    return obs


def get_model(usr_args):
    Your_Model = None
    return Your_Model


def eval(TASK_ENV, model, observation):
    obs = encode_obs(observation)
    instruction = TASK_ENV.get_instruction()

    if len(
            model.obs_cache
    ) == 0:
        model.update_obs(obs)

    actions = model.get_action()

    for action in actions:
        TASK_ENV.take_action(action, action_type='qpos')
        observation = TASK_ENV.get_obs()
        obs = encode_obs(observation)
        model.update_obs(obs)


def reset_model(model):  
    pass
