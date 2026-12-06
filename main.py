"""Team 1 smoke example, not a learned policy."""
from environment.environment import Environment
if __name__=='__main__':
    env=Environment(seed=42)
    print(env.reset(category='multi_step'))
    for sub in env.task['subtasks']:
        state,reward,done,info=env.step(dict(action_type='tool',tool_name=sub['tool_name'],input=sub['input']))
        print(info)
        if done or not info['correct']: break
    if not env.done: print(env.step({'action_type':'stop'}))
