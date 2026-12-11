---
reading_time: true
complexity: advanced
description: "Uncertainty propagation evaluates how uncertain inputs affect model outputs by sampling their joint distribution and computing output statistics."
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

# Uncertainty propagation { #concept-uncertainty-propagation }

Once uncertain inputs are [characterized][concept-uncertainty-characterization],
we are trying to calculate the induced output uncertainties.
This is the purpose of uncertainty propagation.

GEMSEO addresses this via sampling the multidisciplinary system:
the [RandomSpace][gemseo.space.random.RandomSpace]
generates samples from the joint input distribution,
an [EvaluationScenario][gemseo.scenario.evaluation.EvaluationScenario]
evaluates the model at each sample,
and statistics are computed on the resulting output [IODataset][gemseo.dataset.io_dataset.IODataset].

Sampling is not the only way to propagate uncertainties,
although it is the one this page describes.
A first-order [Taylor polynomial][gemseo.discipline.taylor.TaylorDiscipline] of the model
approximates the output statistics
from the value and the derivatives of the model at the mean input.
A [surrogate model](../machine_learning.md),
such as a [polynomial chaos expansion][gemseo.machine_learning.regression.model.pce.PCERegressor],
can be sampled instead of the model,
or give some statistics directly from its coefficients.
Control variates reduce the variance of a Monte Carlo estimator
with a cheap approximation of the model whose statistics are known.
The plugin `gemseo-umdo` uses these approaches
to estimate the statistics of an MDO problem under uncertainty
(see [its documentation](https://gemseo.gitlab.io/dev/gemseo-umdo/latest/)).

## Sampling { #concept-sampling-uncertain-inputs }

Input samples are drawn from the joint probability distribution defined in the [RandomSpace][gemseo.space.random.RandomSpace]
using a design of experiment (DOE) algorithm — typically crude MC or a space-filling variant
such as [Latin hypercube sampling][concept-doe-lhs].
In practice,
we create an [EvaluationScenario][gemseo.scenario.evaluation.EvaluationScenario]
and execute it using a DOE algorithm, e.g. MC.
Behind the scenes,
the latter samples the inputs
and evaluates the multidisciplinary process resulting from the formulation at every sampled input point,
The result is a dataset of input–output pairs,
which is the raw material for both [statistics approximation][concept-output-statistics]
and [sensitivity analysis][concept-sensitivity-analysis].

Then,
the statistics can be estimated empirically,
e.g. $\frac{1}{N}\sum_{i=1}^N Y^{(i)}$ is the estimator of the mean $\mathbb{E}[Y]$.

However,
the convergence rate of MC estimation is $O(N^{-1/2})$, which is relatively slow:
halving the estimation error requires four times as many samples.
However,
this rate is independent of the input dimension,
which makes MC robust in high-dimensional settings.

Space-filling designs,
such as [Latin hypercube sampling][concept-doe-lhs]
and [low-discrepancy sequences][concept-doe-low-discrepancy],
can estimate the statistics more accurately than crude MC with the same number of samples
([read more][concept-samplers-doe]).

## Output statistics { #concept-output-statistics }

The function [create_statistics()][gemseo.uncertainty.create_statistics]
builds a statistics toolbox from the output dataset.
For a model output $Y = f(X)$, typical quantities of interest include:
the mean $\mathbb{E}[Y]$, the variance $\mathbb{V}[Y]$, the standard deviation $\sqrt{\mathbb{V}[Y]}$,
a quantile $q_\alpha$ such that $\mathbb{P}[Y \leq q_\alpha] = \alpha$,
and the probability of exceeding a threshold $y_0$, i.e., $\mathbb{P}[Y > y_0]$.
When this probability is small,
an empirical estimate needs many samples,
and [reliability analysis][concept-reliability-analysis] offers dedicated methods.

Two modes are available:

- [EmpiricalStatistics][gemseo.uncertainty.statistic.empirical.EmpiricalStatistics]:
  compute these quantities of interest directly from the samples,
  without assuming any parametric form for the output distribution.
  Empirical statistics require no modelling assumptions
  but their accuracy depends entirely on the sample size and space-fillingness.
- [OTParametricStatistics][gemseo.uncertainty.statistic.ot_parametric.OTParametricStatistics]
  and [SPParametricStatistics][gemseo.uncertainty.statistic.sp_parametric.SPParametricStatistics]:
  fit a probability distribution to the output samples
  and derive the statistics analytically from the fitted distribution.
  The best distribution is selected from a set of candidates
  using a goodness-of-fit criterion,
  exactly as in [distribution fitting for inputs][concept-choosing-a-distribution-with-data].
  Parametric statistics can be more accurate for small sample sizes
  when the assumed family of distributions is correct,
  but they introduce a modelling error if it is not.

## Going further

!!! explanations
    - [Uncertainty characterization][concept-uncertainty-characterization]
    - [Sensitivity analysis][concept-sensitivity-analysis]
    - [Reliability analysis][concept-reliability-analysis]

!!! how-to
    - [Propagate uncertainty through a discipline][propagate-uncertainty-through-a-discipline]
    - [Compute empirical statistics from a dataset][compute-empirical-statistics-from-a-dataset]
    - [Compute parametric statistics from a dataset][compute-parametric-statistics-from-a-dataset]
    - [Compute statistics from a statistics object][compute-statistics-from-a-statistics-object]
