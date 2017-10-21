Optimization is to approximate the optimal solution http://chart.apis.google.com/chart?{\mathbf%20x}^*  of a function $f$.

I assume that readers are aware of gradient-based optimization: to find a minimum valued solution of a function, follows the negative gradient direction. To do this, the function has several restrictions. It needs to be (almost) differentiable in order to calculate the gradient. To guarantee that the the minimum point of the function can be found, the function needs to be (closely) convex. 

But let's rethink about why gradients can be followed to do the optimization. For a convex function, the negative gradient direction points to the global optimum. In other words, the gradient at a point can tell where better solutions are.