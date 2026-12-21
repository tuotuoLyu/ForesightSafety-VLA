import numpy as np
try:
    pass
except:
    pass


def encode_obs(observation):
    obs = observation
    return obs


def get_model(usr_args):
    Your_Model = None
    return Your_Model


def eval(TASK_ENV, model, observation):
    obs = encode_obs(observation)
    instruction = TASK_ENV.get_instruction()

    if len(model.call(func_name='obs_cache')) == 0:  
        model.update_obs(obs)

    actions = model.call(func_name='get_action', obs=obs)

    for action in actions:
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        obs = encode_obs(observation)
        model.call(func_name='update_obs', obs=obs)
