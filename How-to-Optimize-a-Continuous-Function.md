In mathematical optimization, the [Ackley function](https://en.wikipedia.org/wiki/Ackley_function), which has many local minima,  is a non-convex function used as a performance test problem for optimization algorithms. In 2-dimension, it looks like (from wikipedia)

<table border=0><tr><td width="400px"><img src="https://upload.wikimedia.org/wikipedia/commons/thumb/9/98/Ackley%27s_function.pdf/page1-400px-Ackley%27s_function.pdf.jpg" alt="Expeirment results"/></td></tr></table>

We define the Ackley  function in fx.py for minimization

```python
import numpy as np

def ackley(solution):
    """Ackley function for continuous optimization"""
    x = solution.get_x()
    bias = 0.2
    ave_seq = sum([(i - bias) * (i - bias) for i in x]) / len(x)
    ave_cos = sum([np.cos(2.0*np.pi*(i-bias)) for i in x]) / len(x)
    value = -20 * np.exp(-0.2 * np.sqrt(ave_seq)) - np.exp(ave_cos) + 20.0 + np.e
    return value
```



To analize results of the optimization, we define result analysis function in quick_start.py.

```python
import numpy as np

def result_analysis(results, top):
    """
    Get mean value and standard deviation of best 'top' results.

    :param results: a list of results
    :param top: the number of best results used to calculate mean value and standard deviation
    :return: no return
    """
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
from fx import sphere, ackley
from zoopt import Dimension, Objective, Parameter, Opt, Solution
from zoopt.utils.zoo_global import gl
from quick_start import result_analysis


def minimize_ackley_continuous():
    """
    Continuous optimization example of minimizing the ackley function.

    :return: no return
    """
    t1 = time.clock()
    gl.set_seed(12345)  # set random seed
    repeat = 1  # repeat number of optimization
    result = []
    history = []
    for i in range(repeat):
        # setup optimization problem
        dim_size = 100  # dimensions
        dim_regs = [[-1, 1]] * dim_size  # dimension range
        dim_tys = [True] * dim_size  # dimension type : real
        dim = Dimension(dim_size, dim_regs, dim_tys)  # form up the dimension object
        objective = Objective(ackley, dim)  # form up the objective function
        budget = 50 * dim_size  # number of calls to the objective function
        parameter = Parameter(budget=budget)
        # perform the optimization
        solution = Opt.min(objective, parameter)

        print('solved solution is:')
        solution.print_solution()
        # store the optimization result
        result.append(solution.get_value())

        # for plotting the optimization history
        if i == 0:
            history.append([0 for k in range(budget)])  # init for reducing
        history.append(objective.get_history_bestsofar())
    average_regret = reduce(lambda x, y: np.array(x) + np.array(y), history) / repeat  # get average regret
    plt.plot(average_regret)
    plt.show()
    # plt.savefig("img/ackley_continuous_figure.png")  # uncomment this line and comment last line to save figures
    result_analysis(result, 1)
    t2 = time.clock()
    print('time cost: %f' % (t2 - t1))

if __name__ == '__main__':
    minimize_ackley_continuous()
```



For a few seconds, the optimization is done.  We will get  a regret curve as follows.

<table border=0><tr><td width="400px"><img src="https://github.com/eyounx/ZOOpt/blob/dev/img/ackley_continuous_figure.png?raw=true" alt="Expeirment results"/></td></tr></table>

More concrete examples are available in the `example/simple_functions/continuous_opt.py` file .