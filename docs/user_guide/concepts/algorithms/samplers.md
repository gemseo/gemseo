---
reading_time: true
complexity: intermediate
description: "A sampler, or design of experiments (DOE) algorithm, chooses points of the input space before evaluating the functions there; this page explains the families of designs, their properties and how GEMSEO runs them."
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

# Samplers (DOE) { #concept-samplers-doe }

A sampler is a design of experiments (DOE) algorithm:
it chooses $N$ points $x^{(1)},\ldots,x^{(N)}$ of the input space of a problem,
then evaluates the functions of the problem at each of them.
The set of these points is the *design*.
For example,
to study a simulator with two bounded inputs
within a budget of twenty simulations,
a sampler chooses a design of twenty points
in the rectangle defined by the bounds,
then runs the simulator at each of them.
The choice of a point does not depend on the evaluations at the previous ones:
all of these input samples are known before the first evaluation.
The evaluations can thus be run in any order,
in parallel
or all at once.

A DOE explores how the outputs vary over the input space:
trends, dominant inputs, unexpected behaviors
or a preliminary trade-off analysis.
When the input space is a [random space][concept-random-space],
it propagates the uncertainties to the outputs
([read more][concept-uncertainty-propagation]).
It also builds the training data of a surrogate model,
and some designs are dedicated to the Morris or Sobol' analyses
([read more][concept-sensitivity-analysis]).

The quality of a design depends on its purpose.
A design for a physical experiment favors few levels per input,
i.e. few distinct values of each input,
and a structure facilitating the estimation of a polynomial model,
whereas a design for a numerical simulation favors the coverage of the whole space,
as the model is deterministic and may be strongly non-linear.

A DOE algorithm is selected and configured by its [settings][settings-user-guide].

!!! tutorial
    - [Execute your first design of experiments (DOE)][execute-your-first-design-of-experiments-doe]

!!! warning "Number of samples"
    The setting `n_samples` of most DOE algorithms,
    i.e. the number of points of the design,
    is 1 by default,
    so it must almost always be set
    ([read more][concept-doe-n-samples]).

## Overview of the designs { #concept-doe-which-design }

The designs fall into a few [families][concept-doe-families],
whose properties are summarized below:

| Family | Random or deterministic | Extensible | Number of points | Typical use |
|---|---|---|---|---|
| [Classical][concept-doe-classical] (factorial, composite, Box-Behnken, ...) | deterministic | no | set by $d$ and the levels | polynomial models, physical experiments, low dimension |
| [MC][concept-doe-monte-carlo] | random | yes | free | statistics in high dimension, error estimate |
| [LHS][concept-doe-lhs] | random | no | free | statistics, surrogate models, screening |
| [Optimized LHS, Poisson disk][concept-doe-space-filling] | random | no | free, at most what the radius allows for Poisson disk | surrogate models with few points |
| [Low-discrepancy sequences][concept-doe-low-discrepancy] | deterministic, scrambled or randomly shifted | yes (with the same seed if randomized) | free, powers of 2 for Sobol' | integration, surrogate models, moderate dimension |
| [Diagonal, one-at-a-time, Morris, Sobol' indices][concept-doe-purpose] | deterministic (diagonal, one-at-a-time) or random (Morris, Sobol' indices) | no | set by $d$ | scalable models, sensitivity analysis |

where $d$ is the dimension of the input space
and *extensible* means that points can be added to a design
without losing its properties.

The following figure compares MC sampling, an LHS and two low-discrepancy sequences of 64 points
with the criteria of the [quality of a design][concept-doe-quality].

![Monte Carlo, LHS and low-discrepancy sequences](figs/doe_space_filling.png#only-light)
![Monte Carlo, LHS and low-discrepancy sequences](figs/doe_space_filling_dark.png#only-dark)

*Figure: CD: centered $L^2$ discrepancy, lower is better;
min dist: minimum distance between two points, larger is better.*

## From the unit hypercube to the input space { #concept-doe-unit-hypercube }

A DOE algorithm generates its points in the unit hypercube $[0,1]^d$,
where $d$ is the dimension of the input space.
These points are stored in the attribute [`unit_samples`][gemseo.doe.core.base_doe_library.BaseDOELibrary.unit_samples] of the algorithm.
The input space then maps them to its own points,
stored in the attribute [`samples`][gemseo.doe.core.base_doe_library.BaseDOELibrary.samples]:

- a [design space][concept-design-space] maps them geometrically:
  the $j$-th coordinate $u_j$ becomes $x_j = l_j + u_j (b_j - l_j)$
  where $l_j$ and $b_j$ are the lower and upper bounds of the component.
  So,
  every component must be bounded,
  otherwise the DOE algorithm raises an error;
- a [random space][concept-random-space] maps them iso-probabilistically:
  in the case of independent random variables,
  $x_j = F_j^{-1}(u_j)$
  where $F_j$ is the cumulative distribution function of the $j$-th variable.
  This inverse transform sampling turns a uniform design of the hypercube
  into a design following the distribution of the random variables;
  a dependence structure (copula) is handled by the iso-probabilistic transformation of the space.

The properties of a design are thus properties in the unit hypercube,
carried to the input space by this mapping.

A non-real variable of a design space is mapped as follows:

- **integer variable**:
  the geometric mapping is followed by a rounding to the nearest integer.
  The bounds of an integer variable thus have half the probability of the values between them:
  in the case of the bounds $0$ and $3$,
  the value $0$ is obtained from $u\in[0,1/6]$
  while the value $1$ is obtained from $u\in(1/6,1/2)$,
  a tie being rounded to the nearest even integer;
- **categorical variable**:
  the $n$ labels split $[0, 1]$ into $n$ cells of length $1/n$;
  a coordinate $u$ gives the label at position $\lfloor n u \rfloor$
  (the last one when $u = 1$),
  and the label at position $i$ is mapped to the center $(i + 1/2)/n$ of its cell.
  So,
  each label has the same probability of being sampled;
- **discrete variable**:
  the $n$ choices are mapped as the labels of a categorical variable,
  by their positions.
  So,
  each choice has the same probability of being sampled whatever their spacing,
  e.g. the choices 10, 29 and 30 each have the probability $1/3$,
  and a full factorial design with as many levels as choices
  hits each of them once;
- **catalog variable**:
  the $n$ alternatives of a [catalog variable][concept-catalog-variables]
  are mapped as the labels of a categorical variable,
  by their positions in the catalog.
  So,
  each alternative has the same probability of being sampled,
  and the discipline receives the label or the properties of the sampled alternative.

The following figure shows these mappings for a coordinate $u$ of the unit interval;
each cell is the set of coordinates giving the same value,
and its width is the probability of this value.
The triangles mark the centers of the cells,
encoding the labels of the categorical variable.
The bottom line places the choices of the discrete variable on their own axis:
the cells are equal whatever the spacing of the choices.

![Mapping of the unit interval onto the variables of a design space](figs/doe_variable_mapping.png#only-light)
![Mapping of the unit interval onto the variables of a design space](figs/doe_variable_mapping_dark.png#only-dark)

The width of a cell is the probability of its value
when the coordinate $u$ is uniformly distributed,
as with [Monte Carlo (MC) sampling][concept-doe-monte-carlo]
and [Latin hypercube sampling (LHS)][concept-doe-lhs],
and the limit of its proportion in a [low-discrepancy sequence][concept-doe-low-discrepancy].
A deterministic design with few levels can give other proportions:
for example,
a [full factorial design][concept-doe-classical] with 5 levels
gives the values 0, 1, 2, 2 and 3 to the integer variable above.

The [custom DOE algorithm][concept-doe-purpose] is the exception to this mapping:
its design is given in the input space
and used as such.

??? note "Sampling only the input space"
    A DOE algorithm can also sample a space without evaluating any function,
    with its method
    [sample_space()][gemseo.doe.core.base_doe_library.BaseDOELibrary.sample_space],
    or the unit hypercube of a given dimension,
    with its method
    [sample_unit_hypercube()][gemseo.doe.core.base_doe_library.BaseDOELibrary.sample_unit_hypercube].
    The function [compute_doe()][gemseo.compute_doe] does the same
    from the name or the settings of the algorithm.

## Quality of a design { #concept-doe-quality }

A design for a numerical simulation should spread its points over the hypercube,
leaving no large empty region.
Three criteria measure this quality:

- the **minimum distance** between two points,
  to be maximized:
  a maximin design [@johnson1990] avoids points too close to each other;
- the $\phi_p$ **criterion** [@morris1995],
  to be minimized:
  like the minimum distance,
  it penalizes the points too close to each other,
  but it accounts for all the pairs of points,
  not only for the closest one;
  so,
  it distinguishes two designs with the same minimum distance
  and is smoother to optimize
  (see the note "Formula of the $\phi_p$ criterion" below);
- the **discrepancy**,
  to be minimized,
  which measures the gap between the empirical distribution of the points
  and the uniform distribution,
  by comparing the proportion of the points in a box of the hypercube
  with the volume of this box
  (see the note "Discrepancy measures and integration error"
  of the section [low-discrepancy sequences][concept-doe-low-discrepancy]).
  The centered $L^2$ discrepancy [@hickernell1998]
  can be computed in closed form
  and is invariant by reflection of the coordinates around $1/2$.

??? note "Formula of the $\phi_p$ criterion"
    The $\phi_p$ criterion is
    $\phi_p = \left(\sum_{i<j} d_{ij}^{-p}\right)^{1/p}$
    where $d_{ij}$ is the distance between the $i$-th and $j$-th points.
    The closest pairs of points have the largest terms $d_{ij}^{-p}$,
    all the more so as $p$ is large.
    When $p\to\infty$,
    $\phi_p$ tends to the inverse of the minimum distance,
    so that minimizing $\phi_p$ amounts to maximizing the minimum distance.

The [quality measures][gemseo.doe.doe_quality] of GEMSEO compute these criteria
to compare designs:
[compute_discrepancy()][gemseo.doe.doe_quality.compute_discrepancy]
(the centered $L^2$ discrepancy by default),
[compute_mindist_criterion()][gemseo.doe.doe_quality.compute_mindist_criterion]
and [compute_phip_criterion()][gemseo.doe.doe_quality.compute_phip_criterion]
($p=50$ by default),
or the class [DOEQuality][gemseo.doe.doe_quality.DOEQuality],
whose instances can be compared with each other.

## Families of designs { #concept-doe-families }

The designs fall into a few families,
which differ in how they fill the hypercube.

### Classical designs { #concept-doe-classical }

The classical designs come from the design of physical experiments [@myers2009response].
Each input takes a few values,
called levels,
and the design is built to estimate a polynomial model,
typically of degree 1 or 2,
with few experiments.
Their points are deterministic and include the corners or the faces of the hypercube.

#### Full factorial { #concept-doe-full-factorial }

<div class="grid centered" markdown>
<div markdown>

A **full factorial** design is the grid
of all the combinations of $n_\ell$ levels per input,
so it has $n_\ell^d$ points.

*Figure: $n_\ell = 5$ and $d = 2$, i.e. 25 points.*

</div>
<div markdown>

![Full factorial design](figs/doe_full_factorial.png#only-light)
![Full factorial design](figs/doe_full_factorial_dark.png#only-dark)

</div>
</div>

??? note "Algorithms and settings"
    - [`OT_FULLFACT`][gemseo.doe.OT_FULLFACT_Settings] (OpenTURNS) and [`PYDOE_FULLFACT`][gemseo.doe.PYDOE_FULLFACT_Settings] (pyDOE),
      whose number of points is set by either `n_samples` or `levels`, but not both:
      `levels` gives the number of levels per input,
      either the same for all the inputs (an integer) or one per input (a sequence);
      `n_samples` gives the total number of points,
      the number of levels per input being then $\lfloor N^{1/d} \rfloor$,
      and a warning is logged when the design has fewer than $N$ points.

#### Two-level full factorial { #concept-doe-two-level-full-factorial }

<div class="grid centered" markdown>
<div markdown>

![Two-level full factorial design](figs/doe_two_level_full_factorial.png#only-light)
![Two-level full factorial design](figs/doe_two_level_full_factorial_dark.png#only-dark)

</div>
<div markdown>

A **two-level full factorial** design
is the full factorial design with $n_\ell = 2$,
i.e. the $2^d$ corners of the hypercube.
It estimates the main effects and all the interactions of a model of degree 1 per input.
The main effect of an input is the average change of the output
when this input moves from its low level to its high level;
an interaction between inputs is the part of their joint effect
that their main effects do not explain.

*Figure: $d = 2$, i.e. 4 points.*

</div>
</div>

??? note "Algorithms"
    - [`PYDOE_FF2N`][gemseo.doe.PYDOE_FF2N_Settings] (pyDOE).

#### Plackett-Burman { #concept-doe-plackett-burman }

<div class="grid centered" markdown>
<div markdown>

A **Plackett-Burman** design [@plackett1946]
is a two-level design with a number of points multiple of 4,
just above $d$,
which estimates the main effects only.

*Figure: $d = 3$, i.e. 4 points.*

</div>
<div markdown>

![Plackett-Burman design](figs/doe_plackett_burman.png#only-light)
![Plackett-Burman design](figs/doe_plackett_burman_dark.png#only-dark)

</div>
</div>

??? note "Algorithms and settings"
    - [`PYDOE_PBDESIGN`][gemseo.doe.PYDOE_PBDESIGN_Settings] (pyDOE),
      whose design has as many points as the smallest multiple of 4 greater than $d$;
      this number must be of the form $2^k$, $12 \cdot 2^k$ or $20 \cdot 2^k$,
      otherwise the algorithm fails,
      e.g. for $d=24$ (28 points).

#### Axial { #concept-doe-axial }

<div class="grid centered" markdown>
<div markdown>

![Axial design](figs/doe_axial.png#only-light)
![Axial design](figs/doe_axial_dark.png#only-dark)

</div>
<div markdown>

An **axial** (or star) design
puts $n_\ell$ levels on each side of a center $c$
along each axis,
a level being a distance from $c$;
with $c$,
it has $1+2 n_\ell d$ points.

*Figure: levels 0.5 and 1 ($n_\ell = 2$), $c$ at the center of the hypercube and $d = 2$, i.e. 9 points.*

</div>
</div>

??? note "Algorithms and settings"
    - [`OT_AXIAL`][gemseo.doe.OT_AXIAL_Settings] (OpenTURNS),
      with the settings `levels`,
      the positions of the levels relative to the center,
      as fractions in $(0,1]$ of the distance from the center to the boundary
      (1 reaches the boundary),
      and `centers`,
      the center $c$ of the design in the unit hypercube,
      0.5 by default.
      The levels are symmetrical relative to $c$
      only when $c$ is the center of the hypercube.
      A positive `n_samples` (0 by default) replaces `levels` and `centers`,
      which are then ignored:
      the design is centered at 0.5
      with $n_\ell$ equispaced levels $1/n_\ell, 2/n_\ell, \ldots, 1$,
      $n_\ell$ being the largest number of levels
      whose design has at most `n_samples` points;
      a warning is logged when the design has fewer than `n_samples` points,
      and an error is raised when `n_samples` is too small for a single level.

#### Factorial { #concept-doe-factorial }

<div class="grid centered" markdown>
<div markdown>

A **factorial** design
puts $n_\ell$ levels on each side of a center $c$
along each diagonal of the hypercube,
i.e. the corners of $n_\ell$ nested cubes centered at $c$;
with $c$,
it has $1 + 2^d n_\ell$ points.
It is not to be confused with the full factorial design.

*Figure: levels 0.5 and 1 ($n_\ell = 2$), $c$ at the center of the hypercube and $d = 2$, i.e. 9 points.*

</div>
<div markdown>

![Factorial design](figs/doe_factorial.png#only-light)
![Factorial design](figs/doe_factorial_dark.png#only-dark)

</div>
</div>

??? note "Algorithms and settings"
    - [`OT_FACTORIAL`][gemseo.doe.OT_FACTORIAL_Settings] (OpenTURNS),
      with the same settings `n_samples`, `levels` and `centers` as the [axial design][concept-doe-axial].

#### Composite { #concept-doe-composite }

<div class="grid centered" markdown>
<div markdown>

![Composite design](figs/doe_composite.png#only-light)
![Composite design](figs/doe_composite_dark.png#only-dark)

</div>
<div markdown>

A **composite** design
is the union of the axial and factorial designs with the same levels,
so it has $1 + n_\ell (2d + 2^d)$ points.

*Figure: levels 0.5 and 1 ($n_\ell = 2$), $c$ at the center of the hypercube and $d = 2$, i.e. 17 points.*

</div>
</div>

??? note "Algorithms and settings"
    - [`OT_COMPOSITE`][gemseo.doe.OT_COMPOSITE_Settings] (OpenTURNS),
      with the same settings `n_samples`, `levels` and `centers` as the [axial design][concept-doe-axial].

#### Central composite { #concept-doe-central-composite }

<div class="grid centered" markdown>
<div markdown>

A **central composite** design [@box1951]
combines a two-level factorial design (the corners),
$2d$ axial (or star) points
at a distance $\alpha$ from the center along each axis,
and some center points.
It estimates a model of degree 2.
A circumscribed design puts the axial points outside the factorial cube
($\alpha > 1$);
an inscribed design shrinks the factorial cube so that the axial points lie on the faces;
a face-centered design puts the axial points on the faces of the factorial cube
($\alpha = 1$).
So,
the composite design with the single level 1
is the face-centered central composite design with a single center point;
a smaller level shrinks this design towards its center.

*Figure: default face-centered design and $d = 2$, i.e. 16 points.*

</div>
<div markdown>

![Central composite design](figs/doe_central_composite.png#only-light)
![Central composite design](figs/doe_central_composite_dark.png#only-dark)

</div>
</div>

??? note "Algorithms and settings"
    - [`PYDOE_CCDESIGN`][gemseo.doe.PYDOE_CCDESIGN_Settings] (pyDOE),
      with the settings
      `alpha` (`"orthogonal"` by default or `"rotatable"`),
      `face` (`"ccf"` (face-centered) by default, `"cci"` (inscribed) or `"ccc"` (circumscribed))
      and `center`,
      the numbers of center points in the factorial and axial blocks,
      `(4, 4)` by default.

!!! warning "Points outside the bounds"
    The circumscribed central composite design of
    [`PYDOE_CCDESIGN`][gemseo.doe.PYDOE_CCDESIGN_Settings] (`face="ccc"`)
    puts its axial points outside the hypercube spanned by the factorial points,
    and so outside the bounds of the input space.
    With a design space,
    GEMSEO logs a warning about these points;
    with a random space,
    it raises a `ValueError`.
    The face-centered (default) and inscribed variants
    keep all the points inside the bounds.

#### Box-Behnken { #concept-doe-box-behnken }

<div class="grid centered" markdown>
<div markdown>

![Box-Behnken design](figs/doe_box_behnken.png#only-light)
![Box-Behnken design](figs/doe_box_behnken_dark.png#only-dark)

</div>
<div markdown>

A **Box-Behnken** design [@box1960]
is a three-level design for $d\geq 3$
which avoids the corners of the hypercube.
A common construction uses all the pairs of inputs:
for each pair,
the four corners of a two-level factorial design in these inputs,
the other inputs being at their center,
plus some center points,
i.e. $2d(d-1)$ points plus the center points.
The original design,
based on balanced incomplete blocks,
uses fewer points from $d=6$.

*Figure: $d = 3$, i.e. 15 points.*

</div>
</div>

??? note "Algorithms and settings"
    - [`PYDOE_BBDESIGN`][gemseo.doe.PYDOE_BBDESIGN_Settings] (pyDOE),
      which uses the construction from the pairs of inputs,
      with the setting `center`,
      the number of center points.

These designs suit numerical experiments poorly:

- the number of points of a factorial design grows exponentially with $d$;
- a few levels per input cannot reveal a strongly non-linear behavior
  between them;
- several points share the same value of an input,
  so that the projections of the design onto the inputs are made of a few points.
  If only some inputs are influential,
  most evaluations are wasted;
- the replication of points,
  such as the center points,
  estimates the experimental noise,
  which a deterministic simulator does not have.

The space-filling designs presented below address these limitations
[@fang2006].

??? note "See also"
    The documentation of pyDOE on
    [factorial designs](https://pydoe.github.io/pydoe/reference/factorial/)
    and [response surface designs](https://pydoe.github.io/pydoe/reference/response_surface/),
    and the documentation of OpenTURNS on
    [stratified designs](https://openturns.github.io/openturns/latest/theory/reliability_sensitivity/design_experiment.html).

### Monte Carlo sampling { #concept-doe-monte-carlo }

Monte Carlo (MC) sampling draws $N$ independent points
from the uniform distribution over the hypercube.
In the case of a random space,
the points of the input space are then independent realizations of the random input vector.

The empirical mean $\frac{1}{N}\sum_{i=1}^N f(x^{(i)})$
is an unbiased estimator of the expectation of $f(X)$.
When $f(X)$ has a finite variance,
this estimator has a standard deviation $\sigma/\sqrt{N}$
where $\sigma$ is the standard deviation of $f(X)$.
This convergence rate does not depend on the dimension $d$,
so MC sampling remains usable in high dimension.
But it is slow:
dividing the error by 10 requires 100 times as many points.

The same points also estimate the error,
with a confidence interval of the expectation
(see the note "Confidence interval" below).
A [low-discrepancy sequence][concept-doe-low-discrepancy] gives no such estimate,
unless it is randomized.

??? note "Confidence interval"
    By the central limit theorem,
    $\left[\hat\mu - 1.96\,\hat\sigma/\sqrt{N}, \hat\mu + 1.96\,\hat\sigma/\sqrt{N}\right]$
    is an approximate 95 % confidence interval of the expectation,
    where $\hat\mu$ and $\hat\sigma$ are the empirical mean and standard deviation of the evaluations.

MC sampling is easy to use:
it accepts any number of points,
and points can be added to a design without losing its properties.
However,
by chance,
some points form clusters
while some regions of the hypercube remain empty,
especially with few points
(see the figure of the [overview of the designs][concept-doe-which-design]).
Close points bring almost the same information,
so their evaluations are partly wasted,
and an empty region is not explored at all:
a surrogate model can be inaccurate there
and a local behavior,
such as an optimum or a failure region,
can go unnoticed.
For the estimation of statistics,
this irregularity does not bias the estimators
but slows down their convergence.
The designs presented below spread the points more evenly.

??? note "Algorithms"
    - [`MC`][gemseo.doe.MC_Settings] (SciPy);
    - [`OT_MONTE_CARLO`][gemseo.doe.OT_MONTE_CARLO_Settings] and [`OT_RANDOM`][gemseo.doe.OT_RANDOM_Settings] (OpenTURNS),
      which are two names of the same algorithm.

### Latin hypercube sampling { #concept-doe-lhs }

Latin hypercube sampling (LHS) [@mckay1979] stratifies each input.
The range $[0,1]$ of each coordinate is split into $N$ intervals of length $1/N$,
which the inverse transform sampling maps
to $N$ intervals of equal probability for a random variable.
The hypercube is thus split into $N^d$ cells,
and the design has exactly one point in each interval of each input:

<div class="grid centered" markdown>
<div markdown>

1. choose a cell uniformly among the available cells,
2. take a point in this cell, either at random or at its center,
3. make unavailable the cells sharing an interval with this cell,
4. repeat from step 1 until there is no available cell.

*Figure: an LHS of 10 points in dimension 2; the grid shows the $10^2$ cells.*

</div>
<div markdown>

![Latin hypercube sampling](figs/doe_lhs.png#only-light)
![Latin hypercube sampling](figs/doe_lhs_dark.png#only-dark)

</div>
</div>

??? note "Formula"
    Equivalently,
    the $j$-th coordinate of the $i$-th point is
    $u_j^{(i)} = (\pi_j(i) + v_j^{(i)})/N$
    where $\pi_1,\ldots,\pi_d$ are independent random permutations of $\{0,\ldots,N-1\}$
    and $v_j^{(i)}$ is either a random number in $[0,1)$ or $1/2$.
    With $v_j^{(i)}$ random,
    each point is uniformly distributed over the hypercube,
    so that the empirical mean of the evaluations
    is an unbiased estimator of the expectation;
    this random placement of the points within their cells
    is sometimes called scrambling.
    With $v_j^{(i)} = 1/2$,
    the centered LHS puts each point at the center of its cell.

So,
the projection of the design onto any input is well spread,
whatever the number of points:
an LHS remains efficient when only a few inputs are influential.
For the estimation of an expectation,
LHS asymptotically removes the variance of the additive part of the function [@stein1987],
and an LHS of $N$ points never gives a larger variance
than MC sampling with $N-1$ points [@owen1997].

An LHS does not necessarily fill the hypercube well:
for example,
the points along the diagonal of the hypercube form an LHS,
whose inputs are fully correlated
and whose projection onto any pair of inputs leaves most of the square empty.
An optimized LHS improves this filling
while keeping the stratification of each input
(see the [optimized and space-filling designs][concept-doe-space-filling]).

The number of points of an LHS is fixed at its creation:
adding points to an LHS of size $N$ does not give an LHS of size $N+1$.

??? note "Algorithms"
    - [`OT_LHS`][gemseo.doe.OT_LHS_Settings], [`LHS`][gemseo.doe.LHS_Settings] (with `scramble=True`, by default)
      and [`PYDOE_LHS`][gemseo.doe.PYDOE_LHS_Settings] (without `criterion`)
      take a random point in each cell;
    - [`OT_LHSC`][gemseo.doe.OT_LHSC_Settings], [`LHS`][gemseo.doe.LHS_Settings] (with `scramble=False`)
      and [`PYDOE_LHS`][gemseo.doe.PYDOE_LHS_Settings] (with `criterion="center"`)
      take the center of each cell.
    - [`LHS`][gemseo.doe.LHS_Settings] with `strength=2` generates an orthogonal-array-based LHS
      stratifying the pairs of inputs too;
      its number of points must be $p^2$ with $p$ a prime number
      and the dimension must not exceed $p+1$.

### Optimized and space-filling designs { #concept-doe-space-filling }

A space-filling design spreads its points over the hypercube,
leaving no large empty region
[@fang2006; @Damblin2013],
as measured by the criteria of the [quality of a design][concept-doe-quality].

<div class="grid centered" markdown>
<div markdown>

![Optimized Latin hypercube sampling](figs/doe_optimized_lhs.png#only-light)
![Optimized Latin hypercube sampling](figs/doe_optimized_lhs_dark.png#only-dark)

</div>
<div markdown>

An optimized LHS keeps the stratification of the LHS
and improves one of these criteria [@PARK94; @morris1995]:
either by drawing many LHS and keeping the best one,
or by exchanging coordinates of points between them,
e.g. with simulated annealing,
as the permutations of each column preserve the LHS structure.
Compare the figure with the LHS of the [previous section][concept-doe-lhs].

*Figure: an LHS of 10 points in dimension 2 optimized by simulated annealing.*

</div>
</div>

A Poisson disk design is another space-filling design:
it adds random points one at a time,
rejecting those closer than a given radius to an existing point.

!!! how-to
    - [Improve LHS coverage][]

??? note "Algorithms"
    [`OT_OPT_LHS`][gemseo.doe.OT_OPT_LHS_Settings], [`PYDOE_LHS`][gemseo.doe.PYDOE_LHS_Settings] with a `criterion`
    and the SciPy algorithms with the setting `optimization`
    build optimized designs;
    [`PoissonDisk`][gemseo.doe.PoissonDisk_Settings] builds a Poisson disk design.
    The [DOE catalog](https://gemseo.org/more_on/catalogs/doe/) gives their settings.

### Low-discrepancy sequences { #concept-doe-low-discrepancy }

A low-discrepancy sequence,
a.k.a. quasi-random sequence,
is a deterministic sequence of points
spread more regularly over the hypercube than MC sampling,
i.e. with a lower [discrepancy][concept-doe-quality],
without its clusters and empty regions.
Like MC sampling,
it can be extended with new points.
Estimating an expectation with such a sequence,
the quasi-Monte Carlo method,
converges faster than with MC sampling
(see the note "Discrepancy measures and integration error" below).
This advantage decreases as the dimension increases,
but quasi-Monte Carlo methods remain efficient in higher dimension
when the function depends mostly on a few inputs
or on low-order interactions.

??? note "Discrepancy measures and integration error"
    A discrepancy compares,
    for boxes of $[0,1]^d$,
    the proportion of the $N$ points in a box
    with the volume of the box.
    The star discrepancy is the largest difference
    over the boxes $[0,t)$ anchored at the origin:

    $$
    D_N^* = \sup_{t\in[0,1]^d}
    \left|\frac{\#\{i : u^{(i)}\in[0,t)\}}{N} - \prod_{j=1}^d t_j\right|.
    $$

    The Koksma–Hlawka inequality [@niederreiter1992] bounds the error of the integration:

    $$
    \left|\int_{[0,1]^d} f(u)\,\mathrm{d}u - \frac{1}{N}\sum_{i=1}^N f(u^{(i)})\right|
    \leq V(f)\, D_N^*
    $$

    where $V(f)$ is the variation of $f$ in the sense of Hardy and Krause.
    The first $N$ points of a low-discrepancy sequence
    have a discrepancy $D_N^* = \mathcal{O}((\log N)^d/N)$.
    So,
    for a function of bounded variation,
    i.e. with $V(f) < \infty$,
    the integration error of the quasi-Monte Carlo method
    decreases as $\mathcal{O}((\log N)^d/N)$,
    faster than the $1/\sqrt{N}$ of MC sampling.
    But the factor $(\log N)^d$ grows with the dimension,
    and this asymptotic advantage shows up only for very large $N$
    when $d$ is large.

    The star discrepancy is costly to compute.
    The discrepancies of
    [compute_discrepancy()][gemseo.doe.doe_quality.compute_discrepancy]
    are $L^2$ discrepancies instead:
    they average the squared difference over the boxes
    rather than taking the largest one,
    have closed forms
    and satisfy inequalities of the Koksma–Hlawka type [@hickernell1998].

The main low-discrepancy sequences are:

- the **Halton** sequence [@halton1960],
  which uses a different base for each coordinate,
  the $j$-th prime number $p_j$;
  the reverse Halton sequence
  reduces the correlations between the coordinates;
- the **Faure** sequence [@faure1982],
  which uses a single base for all the coordinates,
  the smallest prime number $p \geq d$;
- the **Sobol'** sequence [@sobol1967],
  which works in base 2 with direction numbers
  that differ from one coordinate to another;
- the **Haselgrove** sequence [@haselgrove1961],
  based on irrational numbers.

Unlike an LHS,
a low-discrepancy sequence can be extended:
the first $N$ points of a sequence of $N' > N$ points
form the sequence of $N$ points.
A design can thus be enriched while keeping its properties.

![Extension of a Sobol' sequence](figs/doe_sobol_sequence.png#only-light)
![Extension of a Sobol' sequence](figs/doe_sobol_sequence_dark.png#only-dark)

The Sobol' sequence has its best uniformity properties
when $N$ is a power of 2.
The quality of a sequence degrades with the dimension,
at a rate depending on the sequence:
the [OpenTURNS documentation](https://openturns.github.io/openturns/latest/theory/reliability_sensitivity/low_discrepancy_sequence.html)
does not recommend the Haselgrove, Faure and Halton sequences
beyond 50, 25 and 8 dimensions respectively,
whereas the Sobol' sequence remains usable in much higher dimension.
The Halton sequence degrades quickly:
the coordinates using large consecutive prime bases are strongly correlated,
so that the projections of the design onto these coordinates show alignments
instead of filling the square.

A random scrambling of all the digits, the digit 0 included,
randomizes a low-discrepancy sequence
while preserving its low discrepancy [@owen1998],
which breaks these alignments,
removes the point at the origin
and makes the quasi-Monte Carlo estimator unbiased.
Repeating the estimation with independent random scramblings
then estimates its error,
as with MC sampling.

![Scrambling](figs/doe_scrambling.png#only-light)
![Scrambling](figs/doe_scrambling_dark.png#only-dark)

??? note "Algorithms and settings"
    - Halton sequence:
      [`OT_HALTON`][gemseo.doe.OT_HALTON_Settings] (OpenTURNS) and [`Halton`][gemseo.doe.Halton_Settings] (SciPy);
      reverse Halton sequence:
      [`OT_REVERSE_HALTON`][gemseo.doe.OT_REVERSE_HALTON_Settings] (OpenTURNS);
      Faure sequence:
      [`OT_FAURE`][gemseo.doe.OT_FAURE_Settings] (OpenTURNS);
      Sobol' sequence:
      [`OT_SOBOL`][gemseo.doe.OT_SOBOL_Settings] (OpenTURNS) and [`Sobol`][gemseo.doe.Sobol_Settings] (SciPy);
      Haselgrove sequence:
      [`OT_HASELGROVE`][gemseo.doe.OT_HASELGROVE_Settings] (OpenTURNS).
    - [`Sobol`][gemseo.doe.Sobol_Settings] and [`Halton`][gemseo.doe.Halton_Settings] (SciPy)
      are scrambled by default (`scramble=True`):
      a linear matrix scrambling with a digital shift for [`Sobol`][gemseo.doe.Sobol_Settings]
      and random permutations of the digits for [`Halton`][gemseo.doe.Halton_Settings].
      [`Sobol`][gemseo.doe.Sobol_Settings] has the setting `bits`,
      the number of bits of the generator (30 by default),
      which limits the number of points to $2^{\text{bits}}$.
    - [`OT_SOBOL`][gemseo.doe.OT_SOBOL_Settings], [`OT_HALTON`][gemseo.doe.OT_HALTON_Settings], [`OT_REVERSE_HALTON`][gemseo.doe.OT_REVERSE_HALTON_Settings], [`OT_FAURE`][gemseo.doe.OT_FAURE_Settings] and [`OT_HASELGROVE`][gemseo.doe.OT_HASELGROVE_Settings]
      (OpenTURNS) are deterministic by default.
      Their setting `random_shift` shifts all the points by a random vector modulo 1,
      drawn with `seed` (Cranley-Patterson rotation),
      which randomizes any of them.
    - The setting `scrambling` of [`OT_HALTON`][gemseo.doe.OT_HALTON_Settings] is
      `"NONE"` by default,
      `"RANDOM"`, for random permutations of the nonzero digits drawn with `seed`,
      or `"REVERSE"`, for the reverse Halton sequence.
      As `"RANDOM"` keeps the digit 0 in place,
      the first coordinate, in base 2, is the same for every seed:
      the points are not uniformly distributed over the seeds
      and the quasi-Monte Carlo estimator is not unbiased.
      Use `random_shift`, alone or with `"RANDOM"`,
      to make it unbiased and estimate its error by repetition.
    - The setting `scrambling` of [`OT_SOBOL`][gemseo.doe.OT_SOBOL_Settings]
      can be `"MULTIDIGIT"` (OpenTURNS 1.28 or later),
      a deterministic multi-digit scrambling,
      which therefore does not randomize the sequence.

### Designs for a purpose { #concept-doe-purpose }

Some DOE algorithms build designs dedicated to a purpose.

#### Diagonal { #concept-doe-diagonal }

<div class="grid centered" markdown>
<div markdown>

The **diagonal** DOE algorithm ([`DiagonalDOE`][gemseo.doe.DiagonalDOE_Settings])
samples the diagonal of the hypercube,
from the lower bounds to the upper bounds,
with $N\geq 2$ equispaced points.
The setting `reverse` gives the variables or components
sampled from the upper bound to the lower bound instead.
It is used to build scalable models,
whose input-output relations are interpolated along this diagonal.

*Figure: $N = 10$ and $d = 2$.*

</div>
<div markdown>

![Diagonal design](figs/doe_diagonal.png#only-light)
![Diagonal design](figs/doe_diagonal_dark.png#only-dark)

</div>
</div>

#### One-at-a-time { #concept-doe-one-at-a-time }

<div class="grid centered" markdown>
<div markdown>

![One-at-a-time design](figs/doe_oat.png#only-light)
![One-at-a-time design](figs/doe_oat_dark.png#only-dark)

</div>
<div markdown>

The **one-at-a-time** DOE algorithm ([`OATDOE`][gemseo.doe.OATDOE_Settings])
starts from an initial point $u$ of the hypercube
and moves its coordinates one after the other by a relative step $\delta < 1/2$
(0.05 by default),
each point moving one more coordinate than the previous one,
subtracting the step instead of adding it when $u_j + \delta \geq 1$.
Its design has $d+1$ points.

*Figure: $u = (0.3, 0.4)$, $\delta = 0.2$ and $d = 2$, i.e. 3 points.*

</div>
</div>

#### Morris { #concept-doe-morris }

<div class="grid centered" markdown>
<div markdown>

The **Morris** DOE algorithm ([`MorrisDOE`][gemseo.doe.MorrisDOE_Settings]) [@morris1991]
repeats the one-at-a-time design from $r$ initial points
generated by another DOE algorithm
([`PYDOE_LHS`][gemseo.doe.PYDOE_LHS_Settings] by default, setting `doe_algo_settings`),
so that its design has $r(d+1)$ points.
It is used by the Morris sensitivity analysis.

*Figure: $r = 4$ trajectories, step 0.15 and $d = 2$, i.e. 12 points.*

</div>
<div markdown>

![Morris design](figs/doe_morris.png#only-light)
![Morris design](figs/doe_morris_dark.png#only-dark)

</div>
</div>

#### Sobol' indices { #concept-doe-sobol-indices }

The **Sobol' indices** DOE algorithm ([`OT_SOBOL_INDICES`][gemseo.doe.OT_SOBOL_INDICES_Settings])
builds the design used by the estimation of the Sobol' indices with OpenTURNS [@saltelli2010]:
from two independent designs $A$ and $B$ of $N$ points,
it builds the $d$ designs where a column of $A$ is replaced by the one of $B$,
and,
for the second-order indices,
the $d$ designs where a column of $B$ is replaced by the one of $A$.
This design has $N(d+2)$ points,
or $N(2d+2)$ with second-order indices when $d>2$.

#### Custom { #concept-doe-custom }

The **custom** DOE algorithm ([`CustomDOE`][gemseo.doe.CustomDOE_Settings])
uses a design given by the user,
either as an array or as a CSV or text file.

!!! how-to
    - [DOE from existing samples][]
    - [DOE from a file][]
    - [Diagonal design of experiments][diagonal-design-of-experiments]

## Number of samples { #concept-doe-n-samples }

Most DOE algorithms have the setting `n_samples`,
the number of points of the design.
It is 1 by default for most of them,
so it must almost always be set.

The number of points of some designs depends on the dimension:

- the full factorial designs can be set by their levels instead,
  see [classical designs][concept-doe-classical];
- the number of points of the central composite, Box-Behnken,
  two-level full factorial, Plackett-Burman,
  axial, factorial and composite designs is set by $d$
  and their specific settings;
  for the last three,
  a positive `n_samples` sets the largest number of points instead,
  see the [axial design][concept-doe-axial];
- the one-at-a-time design has $d+1$ points;
- the Morris design has $r(d+1)$ points:
  when its setting `n_samples` is positive,
  $r$ is the largest integer such that $r(d+1)$ does not exceed it;
  when it is 0 (by default),
  $r$ is the number of points of the design generating the initial points;
- the Sobol' indices design has $N(d+2)$ or $N(2d+2)$ points
  where $N$ is the largest integer such that this number does not exceed `n_samples`;
- the Poisson disk design can have fewer points than `n_samples`, without warning,
  when its setting `radius` leaves no room for more points;
  decrease `radius` to get more points.

## Randomness and reproducibility { #concept-doe-seed }

The DOE algorithms building random designs,
namely MC sampling,
the LHS and its optimized variants,
the Poisson disk design,
the randomly scrambled or randomly shifted low-discrepancy sequences
and the designs built from them,
depend on a random seed.
The seed is given by the setting `seed`
of the algorithms of OpenTURNS and SciPy,
and of [`PYDOE_LHS`][gemseo.doe.PYDOE_LHS_Settings].

When the seed is not set:

- running a script again gives the same designs;
- two successive samplings with the same instance of a DOE algorithm
  ([read more][concept-algorithm-types])
  give different designs,
  except for the Morris design
  (see the note "Default seed" below).

When the seed is set,
the sampling gives the same design every time.
The DOE algorithms building deterministic designs ignore the seed.

??? note "Default seed"
    When the seed is not set,
    the DOE algorithm uses its own seed,
    which starts at 0 and is incremented before each sampling:
    two successive samplings with the same instance of the DOE algorithm
    use the seeds 1 and 2 and so give different designs,
    while a script remains reproducible from one execution to another.
    The Morris design is an exception:
    it draws its initial points with a new instance of a DOE algorithm at each sampling,
    so it gives the same design every time
    unless the seed of the settings of this inner DOE algorithm (`doe_algo_settings`)
    is changed.

!!! how-to
    - [Ensure reproducibility in a DOE][]

## Evaluation of the samples { #concept-doe-evaluation }

The DOE algorithm evaluates the functions of the problem at the points of the design,
in one of three ways:

- **serially, one point at a time**, by default;
- **in parallel, one point at a time**,
  with up to `n_processes` processes,
  waiting `wait_time_between_samples` seconds between two launches;
  the points are stored in the [database][concept-database] in the order of the design,
  whatever the order of the evaluations;
- **serially, all the points at once**,
  when `vectorize` is `True`:
  the functions are called once with the array of all the points,
  one point per row.
  The functions must then support such an array,
  and this mode is incompatible with `n_processes > 1`
  and with the preprocessors presented below.

The DOE algorithm evaluates the outputs (if `eval_func` is `True`, by default)
and their Jacobians (if `eval_jac` is `True`, `False` by default).
A callback can be called after each evaluation,
with the index of the point and the evaluations,
and a preprocessor before,
with the index of the point
(settings `callbacks` and `preprocessors`
of [BaseDOESettings][gemseo.doe.core.base_doe_settings.BaseDOESettings]).

Unlike an optimizer,
a DOE algorithm does not stop when a function returns NaN:
the following points are evaluated.
When the points are evaluated one at a time in serial
and the evaluation at a point raises a [`ValueError`][ValueError],
the DOE algorithm logs it and continues with the next point,
which skips this point.
In parallel (`n_processes > 1`),
the DOE algorithm does the same with any exception;
if `use_database` is `True`,
the entries of the points whose evaluation fails are then removed from the database.
When the points are evaluated all at once (`vectorize=True`),
an exception stops the DOE algorithm.

These settings are shared by all the DOE algorithms
([BaseDOESettings][gemseo.doe.core.base_doe_settings.BaseDOESettings]).

!!! how-to
    - [Use multi-processing for your DOE][use-multi-processing-for-your-doe]
    - [Batch sampling for an evaluation problem][]
    - [Batch sampling for a scenario][]
    - [Skip samples during a DOE][]

## Result { #concept-doe-result }

The evaluations are stored in the [database][concept-database] of the problem,
from which a dataset can be exported for post-processing.
When the problem is an [optimization problem][concept-optimization-problem]
and the outputs are evaluated,
the DOE algorithm also returns an
[OptimizationResult][gemseo.optimization.result.OptimizationResult],
built as for an [optimizer][concept-optimizer-result]:
the best feasible point of the design,
or the least infeasible one.
When the problem is an [evaluation problem][concept-evaluation-problem],
the DOE algorithm returns no result.

## Wrapped libraries { #concept-doe-wrapped-libraries }

GEMSEO wraps DOE algorithms of third-party libraries,
namely [OpenTURNS](https://openturns.github.io/openturns/latest/user_manual/designs_of_experiments.html),
[SciPy](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html) (`scipy.stats.qmc`)
and [pyDOE](https://pydoe.github.io/pydoe/theory/choosing-design/).
Plugins wrap other libraries.
GEMSEO also implements its own algorithms:
the custom, diagonal, one-at-a-time and Morris DOE algorithms.

The settings models of the algorithms are in the
[`gemseo.doe`][gemseo.doe] package.

!!! note "Available algorithms"
    The [DOE catalog](https://gemseo.org/more_on/catalogs/doe/)
    lists the available algorithms,
    including the ones of the plugins.
