We define the Ackley function under noise in fx.py for minimization.

```python
import numpy as np

# Ackley function for continuous optimization
def ackley(solution):
    x = solution.get_x()
    bias = 0.2
    ave_seq = sum([(i - bias) * (i - bias) for i in x]) / len(x)
    ave_cos = sum([np.cos(2.0*np.pi*(i-bias)) for i in x]) / len(x)
    value = -20 * np.exp(-0.2 * np.sqrt(ave_seq)) - np.exp(ave_cos) + 20.0 + np.e
    return value


def ackley_noise_creator(mu, sigma):
    return lambda solution: ackley(solution) + np.random.normal(mu, sigma, 1)
```



Define result analysis function in quick_start.py.

```python
import numpy as np

# get mean value and standard deviation of best 'top' results
def result_analysis(results, top):
    limit = top if top < len(results) else len(results)
    results.sort()
    top_k = results[0:limit]
    mean_r = np.mean(top_k, dtype=np.float64)
    std_r = np.std(top_k, dtype=np.float64)
    print('%f +- %f' % (float(mean_r), float(std_r)))
    return
```



Then, use ZOOpt to optimize this function.

```python
import matplotlib.pyplot as plt
import time
import numpy as np
from fx import ackley, ackley_noise_creator
from zoopt import Dimension, Objective, Parameter, Opt, Solution
from zoopt.utils.zoo_global import gl
from quick_start import result_analysis


# ssracos example for minimizing ackley with Gaussian noise
def minimize_ackley_continuous_noisy():
    gl.set_seed(10001)  # set random seed
    t1 = time.clock()
    repeat = 1  # repeat of optimization experiments
    result = []
    history = []
    for i in range(repeat):
        # setup optimization problem
        ackley_noise_func = ackley_noise_creator(0, 0.1)
        dim_size = 100  # dimensions
        dim_regs = [[-1, 1]] * dim_size  # dimension range
        dim_tys = [True] * dim_size  # dimension type : real
        dim = Dimension(dim_size, dim_regs, dim_tys)  # form up the dimension object
        objective = Objective(ackley_noise_func, dim, balance_rate=0.5)  # form up the objective function
        budget = 200000  # 20*dim_size  # number of calls to the objective function
        # suppression=True means optimize with value suppression, which is a noise handling method
        # non_update_allowed=500 and resample_times=100 means if the best solution doesn't change for 500 budgets,
        # the best solution will be evaluated repeatedly for 100 times
        parameter = Parameter(budget=budget, suppression=True, non_update_allowed=500, resample_times=100)
        parameter.set_positive_size(5)
        # perform the optimization
        solution = Opt.min(objective, parameter)

        print('solved solution is:')
        solution.print_solution()
        true_result = ackley(solution)
        result.append(true_result)
        # store the optimization result
        result.append(true_result)

        # for plotting the optimization history
        if i == 0:
            history = np.array(objective.get_history_bestsofar())  # init for reducing
    plt.plot(history)
    plt.show()
    # plt.savefig("img/ackley_continuous_noisy_figure.png")  # uncomment this line and comment last line to save figures
    result_analysis(result, 1)
    t2 = time.clock()
    print('time cost: %f' % (t2 - t1))

if __name__ == '__main__':
    minimize_ackley_continuous_noisy()

```



For a few seconds, the optimization is done.  We will get regret curve as follows.

<table border=0><tr><td width="400px"><img src="https://github.com/eyounx/ZOOpt/blob/dev/img/ackley_continuous_noisy_figure.png?raw=true" alt="Expeirment results"/></td></tr></table>

More concrete examples are available in the `example/simple_functions/opt_under_noise.py` file.