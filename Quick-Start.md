ZOOpt is a python package of Zeroth-Order Optimization.

Zeroth-order optimization (a.k.a. derivative-free optimization/black-box optimization) does not rely on the gradient of the objective function, but instead, learns from samples of the search space. It is suitable for optimizing functions that are nondifferentiable, with many local minima, or even unknown but only testable.

## Required packages

This package requires the following packages:

- Python version 2.7 or 3.5
- `numpy` http://www.numpy.org
- `matplotlib`  http://matplotlib.org/

The easiest way to get these is to use [pip](https://pypi.python.org/pypi/pip) or [conda](https://www.anaconda.com/what-is-anaconda/) environment manager. Typing the following command in your terminal will install all required packages in your Python environment.

```
$ conda install numpy matplotlib
```

or 

```
$ pip install numpy matplotlib
```

## Getting and installing ZOOpt

The easiest way to get ZOOpt is to type `pip install zoopt` in you terminal/command line.

If you want to install ZOOpt by source code, download this project and sequentially run following commands in your terminal/command line.

```
$ python setup.py build
$ python setup.py install
```

## A quick example

We define the Ackley function for minimization

```python
def ackley(solution):
    """Ackley function for continuous optimization"""
    x = solution.get_x()
    bias = 0.2
    ave_seq = sum([(i - bias) * (i - bias) for i in x]) / len(x)
    ave_cos = sum([np.cos(2.0*np.pi*(i-bias)) for i in x]) / len(x)
    value = -20 * np.exp(-0.2 * np.sqrt(ave_seq)) - np.exp(ave_cos) + 20.0 + np.e
    return value
```

Ackley function is a classical function with many local minima. In 2-dimension, it looks like (from wikipedia)

<table border=0><tr><td width="400px"><img src="https://upload.wikimedia.org/wikipedia/commons/thumb/9/98/Ackley%27s_function.pdf/page1-400px-Ackley%27s_function.pdf.jpg" alt="Expeirment results"/></td></tr></table>

Then, use ZOOpt to optimize a 100-dimension Ackley function

```python
from zoopt import Dimension, Objective, Parameter, ExpOpt

if __name__ == '__main__':
    dim = 100  # dimension
    objective = Objective(ackley, Dimension(dim, [[-1, 1]] * dim, [True] * dim))  # setup objective
    parameter = Parameter(budget=100 * dim)
    # repeat: repeat times of the optimization
    # plot: whether to plot optimization progress
    solution_list = ExpOpt.min(objective, parameter, repeat=1, plot=True)  
```

For a few seconds, the optimization is done. The terminal/command line will show optimization result
<table border=0><tr><td width="400px"><img src="https://github.com/eyounx/ZOOpt/blob/dev/img/quick_start_cmd.png?raw=true" alt="Expeirment results"/></td></tr></table>
Visualized optimization progress looks like

<table border=0><tr><td width="400px"><img src="https://github.com/eyounx/TMP/blob/master/ZOO/quick_start.png?raw=true" alt="Expeirment results"/></td></tr></table>

More examples are available in the `example` fold.