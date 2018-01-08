Many real-world environments are noisy, where solution evaluations are inaccurate due to the noise. Noisy evaluation can badly injure derivative-free optimization, as it may make a worse solution looks better. 

We implement a noise handling method called value suppression in ZOOpt and combine it with a state-of-the-art derivative-free optimization algorithm SRacos. 

In this page, we provide an example of how to use ZOOpt to optimize a noisy function.

We define the Ackley function under noise in simple_function.py for minimization.

```python
import numpy as np

def ackley(solution):
    """
    Ackley function for continuous optimization
    """
    x = solution.get_x()
    bias = 0.2
    ave_seq = sum([(i - bias) * (i - bias) for i in x]) / len(x)
    ave_cos = sum([np.cos(2.0*np.pi*(i-bias)) for i in x]) / len(x)
    value = -20 * np.exp(-0.2 * np.sqrt(ave_seq)) - np.exp(ave_cos) + 20.0 + np.e
    return value


def ackley_noise_creator(mu, sigma):
    """
    Ackley function under noise
    """
    return lambda solution: ackley(solution) + np.random.normal(mu, sigma, 1)
```

Then, define corresponding *objective* and *parameter*. 

To use noise handling method in ZOOpt, users should  set  **noise_handling=True**, **suppression=True**, **non_update_allowed**, **resample_times** in *parameter*.

```python
ackley_noise_func = ackley_noise_creator(0, 0.1)
dim_size = 100  # dimensions
dim_regs = [[-1, 1]] * dim_size  # dimension range
dim_tys = [True] * dim_size  # dimension type : real
dim = Dimension(dim_size, dim_regs, dim_tys)  # form up the dimension object
objective = Objective(ackley_noise_func, dim)  # form up the objective function
```

```python
budget = 200000  
# number of calls to the objective function
# suppression=True means optimize with value suppression, which is a noise handling method
# non_update_allowed=500 and resample_times=100 means if the best solution doesn't change for 500 budgets, the best solution will be evaluated repeatedly for 100 times
parameter = Parameter(budget=budget, noise_handling=True, suppression=True, non_update_allowed=500, resample_times=100)
parameter.set_positive_size(5)
```

Finally, use ZOOpt to optimize this function.

```python
solution_list = ExpOpt.min(objective, parameter, repeat=1, plot=True)
```

The whole process lists below.

```python
from simple_function import ackley, ackley_noise_creator
from zoopt import Dimension, Objective, Parameter, ExpOpt, Solution

def minimize_ackley_continuous_noisy():
    """
    SSRacos example of minimizing ackley function under Gaussian noise

    :return: no return
    """
    ackley_noise_func = ackley_noise_creator(0, 0.1)
    dim_size = 100  # dimensions
    dim_regs = [[-1, 1]] * dim_size  # dimension range
    dim_tys = [True] * dim_size  # dimension type : real
    dim = Dimension(dim_size, dim_regs, dim_tys)  # form up the dimension object
    objective = Objective(ackley_noise_func, dim)  # form up the objective function
    
    budget = 200000  # number of calls to the objective function
    # noise_handling=True, suppression=True means optimizing with value suppression, which is a noise handling method
    # non_update_allowed=500 and resample_times=100 means if the best solution doesn't change for 500 budgets,
    # the best solution will be evaluated repeatedly for 100 times
    # balance_rate is a parameter for exponential weight average of several evaluations of one sample
    parameter = Parameter(budget=budget, noise_handling=True, suppression=True, non_update_allowed=500, resample_times=100, balance_rate=0.5)
    parameter.set_positive_size(5)

    solution_list = ExpOpt.min(objective, parameter, repeat=1, plot=True)

if __name__ == '__main__':
    minimize_ackley_continuous_noisy()
```

For a few seconds, the optimization is done. Visualized optimization progress looks like

<table border=0><tr><td width="400px"><img src="https://github.com/eyounx/ZOOpt/blob/dev/img/ackley_continuous_noisy_figure.png?raw=true" alt="Expeirment results"/></td></tr></table>

More concrete examples are available in the `example/simple_functions/opt_under_noise.py` file.