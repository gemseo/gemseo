---
reading_time: true
complexity: beginner
description: "Single-objective optimization problems bundled with GEMSEO for benchmarking and illustrating optimization algorithms."
tags: ['user_guide']
search:
  boost: 2
---

<!--
 Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

 This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
 International License. To view a copy of this license, visit
 http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
 Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

# Optimization problems { #concept-optimization-problems }

The [gemseo.problem.optimization][gemseo.problem.optimization] package provides single-objective
[OptimizationProblem][gemseo.optimization.problem.OptimizationProblem] instances
for benchmarking and illustrating optimization algorithms.
All problems include analytical Jacobians.

## Rosenbrock { #concept-rosenbrock }

The Rosenbrock function is a classic non-convex benchmark:

$$f(x) = \sum_{i=1}^{n-1} \left[100\,(x_{i+1} - x_i^2)^2 + (1 - x_i)^2\right]$$

It has a global minimum at $x = (1, \ldots, 1)$ with $f = 0$,
located inside a long, narrow, parabolic-shaped flat valley.
The default domain is $[-2, 2]^n$ with $n = 2$.

??? abstract "API"

    - [Rosenbrock][gemseo.problem.optimization.rosenbrock.Rosenbrock]

## Multi-fidelity Rosenbrock { #concept-rosen-mf }

[RosenMF][gemseo.problem.optimization.rosen_mf.RosenMF] is a
[Discipline][gemseo.core.discipline.discipline.Discipline]
that wraps the Rosenbrock function with a fidelity level:

$$y = \text{fidelity} \times f_{\text{Rosenbrock}}(x)$$

where $f_{\text{Rosenbrock}}$ is the standard $n$-dimensional Rosenbrock function.
Setting `fidelity = 1` recovers the exact function.
This discipline is intended for benchmarking multi-fidelity optimization and surrogate
strategies that combine cheap low-fidelity evaluations with expensive high-fidelity ones.

??? abstract "API"

    - [RosenMF][gemseo.problem.optimization.rosen_mf.RosenMF]

## Rastrigin { #concept-rastrigin }

The Rastrigin function is a highly multimodal benchmark:

$$f(x) = 10n + \sum_{i=1}^{n} \left[x_i^2 - 10\cos(2\pi x_i)\right]$$

The global minimum is at $x = 0$ with $f = 0$, surrounded by a large number of local
minima that are regularly distributed.
The problem is defined on $[-0.1, 0.1]^2$ by default.

??? abstract "API"

    - [Rastrigin][gemseo.problem.optimization.rastrigin.Rastrigin]

## Power2 { #concept-power2 }

Power2 is a constrained quadratic problem:

$$\min_{x \in \mathbb{R}^3} \; x_0^2 + x_1^2 + x_2^2$$

subject to

$$x_0^3 - 0.5 \geq 0, \quad x_1^3 - 0.5 \geq 0, \quad x_2^3 - 0.9 = 0.$$

The analytical optimum is $x^* = (0.5^{1/3},\, 0.5^{1/3},\, 0.9^{1/3})$.

??? abstract "API"

    - [Power2][gemseo.problem.optimization.power_2.Power2]

## Hock-Schittkowski 71 { #concept-hs71 }

Problem 71 from Hock & Schittkowski [@hock1981test] is a nonlinear programming benchmark:

$$\min_{x \in [1,5]^4} \; x_1\,x_4\,(x_1 + x_2 + x_3) + x_3$$

subject to

$$x_1\,x_2\,x_3\,x_4 \geq 25, \quad x_1^2 + x_2^2 + x_3^2 + x_4^2 = 40.$$

The analytical optimum is known and can be retrieved via `get_solution()`.

??? abstract "API"

    - [HockSchittkowski71][gemseo.problem.optimization.hock_schittkowski_71.HockSchittkowski71]

## Knapsack { #concept-knapsack }

The knapsack problem [@kellerer2004knapsack] is an integer linear programming benchmark.
Given $n$ items of values $v_i$ and weights $w_i$,
choose the numbers of copies $x_i$ of the items to pack in a knapsack
so as to maximize its value
while respecting its weight capacity $W$,
its capacity in number of items $N$,
or both:

$$\max_{x \in \mathbb{N}^n} \; \sum_{i=1}^n v_i x_i$$

subject to

$$\sum_{i=1}^n w_i x_i \leq W, \quad \sum_{i=1}^n x_i \leq N, \quad x_i \leq u_i.$$

Each item is packed at most once by default ($u_i = 1$).
The maximum numbers of copies $u_i$ can also be set or removed.
[Knapsack.create_random()][gemseo.problem.optimization.knapsack.Knapsack.create_random] creates a problem with random items.

??? abstract "API"

    - [Knapsack][gemseo.problem.optimization.knapsack.Knapsack]

## Analytic bivariate quadratic { #concept-analytic-bivariate-quadratic }

This unconstrained problem mixes an integer variable $x_1$ and a real variable $x_2$,
to test the optimization algorithms handling mixed variables:

$$\max_{x_1 \in \{-5, \ldots, 5\},\, x_2 \in [-5, 4]} \; x_1 + x_2^2$$

The maximum is $f(5, -5) = 30$ and can be retrieved via [get_solution()][gemseo.problem.optimization.analytic_bivariate_quadratic.AnalyticBivariateQuadratic.get_solution].

??? abstract "API"

    - [AnalyticBivariateQuadratic][gemseo.problem.optimization.analytic_bivariate_quadratic.AnalyticBivariateQuadratic]
