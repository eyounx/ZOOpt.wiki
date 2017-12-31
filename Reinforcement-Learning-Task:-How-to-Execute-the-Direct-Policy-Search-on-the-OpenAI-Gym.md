
To simplify the process of running direct policy search on the OpenAI Gym, we provide necessary APIs in `example/direct_policy_search_for_gym/gym_task.py` file.

Then we provide a function for running test in `example/direct_policy_search_for_gym/example.py` file.

```python
from gym_task import GymTask
from zoopt import Dimension, Objective, Parameter, Opt, Solution
import matplotlib.pyplot as plt
import numpy as np

def run_test(task_name, layers, in_budget, max_step, repeat, terminal_value=None):
    """
    Api of running direct policy search for gym task.

    :param task_name: gym task name
    :param layers:
        layer information of the neural network
        e.g., [2, 5, 1] means input layer has 2 neurons, hidden layer(only one) has 5 and output layer has 1.
    :param in_budget:  number of calls to the objective function
    :param max_step: max step in gym
    :param repeat:  repeat number in a test
    :param terminal_value: algorithm should stop when such value is reached
    :return: no return
    """
    gym_task = GymTask(task_name)  # choose a task by name
    gym_task.new_nnmodel(layers)  # construct a neural network
    gym_task.set_max_step(max_step)  # set max step in gym

    budget = in_budget  # number of calls to the objective function
    rand_probability = 0.95  # the probability of sample in model

    # set dimension
    dim_size = gym_task.get_w_size()
    dim_regs = [[-10, 10]] * dim_size
    dim_tys = [True] * dim_size
    dim = Dimension(dim_size, dim_regs, dim_tys)

    # form up the objective function
    objective = Objective(gym_task.sum_reward, dim)
    # by default, the algorithm is sequential RACOS
    parameter = Parameter(budget=budget, autoset=True,
                          terminal_value=terminal_value)
    parameter.set_probability(rand_probability)

    result = []
    total_sum = 0
    total_step = []
    print('solved solution is:')
    for i in range(repeat):
        ins = Opt.min(objective, parameter)
        result.append(ins.get_value())
        total_sum += ins.get_value()
        ins.print_solution()
        print("total step %s" % gym_task.total_step)
        total_step.append(gym_task.total_step)
        gym_task.total_step = 0
        history = np.array(objective.get_history_bestsofar())  # init for reducing
        plt.plot(history)
        objective.clean_history()  # clean history
    # plt.show()
    plt.savefig("img/direct_policy_search_for_gym.png")  # uncomment this line and comment last line to save figures
    print(result)  # results in repeat times
    print(total_sum/len(result))  # average result
    print(total_step)
    print("------------------------avg total step %s" % (sum(total_step)/len(total_step)))
```

Users can run a test in few lines.

```python
if __name__ == '__main__':
    mountain_car_layers = [2, 5, 1]
    run_test('MountainCar-v0', mountain_car_layers, 2000, 1000, 1)
```

For a few seconds, the optimization is done.  We will get regret curve as follows.

<table border=0><tr><td width="400px"><img src="https://github.com/eyounx/ZOOpt/blob/dev/img/direct_policy_search_for_gym.png?raw=true" alt="Expeirment results"/></td></tr></table>

More concrete examples are available in the `example/direct_policy_search_for_gym` directory .