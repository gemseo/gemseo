---
reading_time: true
complexity: advanced
description: "Reliability analysis estimates the probability of a rare event, e.g. an output exceeding a threshold, with sampling, variance reduction or approximation methods such as FORM."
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

# Reliability analysis { #concept-reliability-analysis }

Reliability analysis estimates the probability $\mathbb{P}[E]$ of an event $E$,
e.g. a disciplinary output exceeding a threshold,
when the inputs are uncertain.
This event is often a failure of the system,
so $\mathbb{P}[E]$ is also called the probability of failure.

[Uncertainty propagation][concept-uncertainty-propagation]
can estimate this probability with a crude Monte Carlo (MC) method:
the estimator is the fraction of samples that fall in the event.
This becomes too costly
when the event is rare,
because most of the samples are then wasted outside the event.
Reliability analysis offers more efficient algorithms for this case,
based on variance reduction or on an approximation of the failure domain.

In a reliability study,
reliability analysis is often the first of three steps:
*assess* the probability that a requirement is not met at a given design,
*explain* which uncertain inputs lead to this event
with a [reliability-oriented sensitivity analysis (ROSA)][concept-sensitivity-analysis],
and *solve* an optimization problem under a constraint on this probability,
a.k.a. reliability-based design optimization (RBDO).

## Event and limit state function { #concept-reliability-event }

Let $U$ be the random input vector
defined in the user space, a.k.a. physical space,
with probability density function $f_U$.
An event is described by a limit state function $g$ such that

$$\mathcal{E}=\{u : g(u)\le 0\},
\qquad
\mathbb{P}[E]=\int \mathbb{1}_{\mathcal{E}}(u)\,f_U(u)\,\mathrm{d}u,$$

where $\mathcal{E}$ is the failure domain,
$\mathbb{1}_{\mathcal{E}}$ its indicator function,
and $E=\{U\in\mathcal{E}\}$ is the event.
The surface $\{u : g(u)=0\}$ is the limit state surface.

![Failure domain, limit state surface and contours of the input density in the physical space](figs/reliability_physical_space.png)

The figure shows an event of two independent inputs,
a log-normal one and a Gumbel one:
the contours of $f_U$,
the limit state surface
and the failure domain,
far in the tail of the distribution.

For a disciplinary output function $y$ and a threshold $t$,
the event $y(U)>t$ is described by the limit state function $g(u)=t-y(u)$,
and the event $y(U)<t$ by $g(u)=y(u)-t$.
In GEMSEO, a user does not write $g$:
an [Event][gemseo.uncertainty.reliability.event.Event] is built by comparing
an [EventVariable][gemseo.uncertainty.reliability.event_variable.EventVariable]
to a threshold with `<`, `<=`, `>` or `>=`,
and the algorithms deduce the limit state function from it.

Elementary events can be combined into a system event,
with `&` for the intersection (AND), `|` for the union (OR) and `~` for the negation (NOT),
e.g. `(y1 < 3) & (y2 > 4) | (y3 > 400)`.
The membership in a closed interval,
built with
[isin()][gemseo.uncertainty.reliability.event_variable.EventVariable.isin],
is the intersection of two elementary events.
See [Define an event][define-an-event] to build such events.

## Approximation methods { #concept-reliability-approximation }

These methods approximate the failure domain in the standard space,
around its most probable point,
and need few evaluations of the model.

### Standard space { #concept-standard-space }

Most reliability methods work in the standard space,
where the inputs are independent standard normal variables.
An isoprobabilistic transformation $T$ maps the physical inputs $U$
to $\Xi=T(U)\sim\mathcal{N}(0, I_d)$,
where $d$ is the number of random scalar inputs.

When the inputs are independent,
the transformation applies to each input $i$ separately:
$\xi_i=\Phi^{-1}(F_i(u_i))$,
where $F_i$ is the cumulative distribution function of $U_i$
and $\Phi$ the one of the standard normal distribution.
When the inputs are dependent,
$T$ is either the Rosenblatt transformation [@Rosenblatt1952],
which needs the conditional distributions,
or the Nataf transformation [@Lebrun2009],
which assumes an elliptical copula
and needs the marginal distributions and the correlation matrix of this copula.
OpenTURNS,
whose reliability analysis methods are integrated by GEMSEO,
uses the Nataf transformation for an elliptical copula
and the Rosenblatt transformation otherwise.

The limit state function in the standard space is $G=g \circ T^{-1}$,
so $\mathbb{P}[E]=\mathbb{P}[G(\Xi)\le 0]$.

### Design point { #concept-design-point }

The design point $\xi^*$,
a.k.a. most probable failure point (MPFP),
is the solution of the constrained optimization problem

$$\xi^*=\arg\min_{\xi}\ \lVert \xi\rVert
\quad\text{subject to}\quad G(\xi)=0.$$

It is the point of the limit state surface closest to the origin of the standard space.
When the origin lies outside the failure domain,
it is also the closest point of the failure domain,
hence the most probable one, as its name suggests,
because the density $\varphi_d(\xi)\propto e^{-\lVert \xi\rVert^2/2}$ of $\mathcal{N}(0, I_d)$
decreases when $\lVert \xi\rVert$ increases.
Otherwise,
the most probable point of the failure domain is the origin
and the design point is the most probable point of the complementary event.
This is a statement in the standard space:
the point $u^*=T^{-1}(\xi^*)$,
the physical counterpart of the design point,
is not necessarily the point of the failure domain where $f_U$ is the largest.

![Failure domain, design point, reliability index and FORM hyperplane in the standard space](figs/reliability_standard_space.png)

The figure shows the contours of the density of $\Xi$,
the failure domain bounded by the limit state surface,
the design point $\xi^*$
and its distance $\beta$ to the origin,
which the next section defines.

An optimization algorithm finds the design point.
The FORM algorithms interfaced from OpenTURNS use the optimizers,
[OTCobyla][gemseo.uncertainty.reliability.openturns.optimizer.OTCobyla] (default),
[OTAbdoRackwitz][gemseo.uncertainty.reliability.openturns.optimizer.OTAbdoRackwitz]
or [OTNLopt][gemseo.uncertainty.reliability.openturns.optimizer.OTNLopt].
The design point is available in
[FORMResult.design_point][gemseo.uncertainty.reliability.openturns.form_result.FORMResult.design_point],
both in the standard space and in the physical space.

### Reliability index, FORM and SORM { #concept-form }

The Hasofer-Lind reliability index [@HasoferLind1974] is the distance
between the origin and the design point in the standard space:
$\beta=\lVert \xi^*\rVert$.
By definition, this index is never negative.
When the origin lies outside the failure domain,
the larger $\beta$,
the rarer the event.
The generalized reliability index $\beta_g=-\Phi^{-1}(\mathbb{P}[E])$ [@DitlevsenMadsen1996]
extends it to any probability:
with the FORM approximation below,
it equals $\beta$
when the origin lies outside the failure domain,
and $-\beta$ otherwise.

The first-order reliability method (FORM)
replaces the limit state surface by its tangent hyperplane at the design point
(dashed blue line in the figure above),
so the probability of the event is approximated by

$$\mathbb{P}[E]\approx\Phi(-\beta).$$

This approximation is accurate
when the limit state is nearly linear near $\xi^*$.
When the origin lies in the failure domain,
FORM applies this formula to the complementary event,
so that $\mathbb{P}[E]\approx 1-\Phi(-\beta)=\Phi(\beta)$,
which is larger than 1/2.

For a linear limit state function of normal inputs,
and when the origin lies outside the failure domain,
$\beta$ is the mean of the limit state function divided by its standard deviation,
i.e. the number of standard deviations between the mean behaviour and the limit state.
The reliability index can also be more convenient than $\mathbb{P}[E]$ to compare small probabilities,
as it varies by a few units when $\mathbb{P}[E]$ varies by several orders of magnitude:
$\beta=3$, 4 and 5 correspond to $\Phi(-\beta)\approx 1.3\times10^{-3}$, $3.2\times10^{-5}$ and $2.9\times10^{-7}$.
For this reason,
engineers often express a reliability requirement as a target reliability index.

The second-order reliability method (SORM)
corrects the FORM approximation with the curvatures $\kappa_1,\ldots,\kappa_{d-1}$
of the limit state surface at $\xi^*$.
For instance,
Breitung's formula [@Breitung1984] reads

$$\mathbb{P}[E]\approx\Phi(-\beta)\prod_{i=1}^{d-1}\left(1+\beta\kappa_i\right)^{-1/2},$$

where a curvature is positive
when the limit state surface curves away from the origin,
i.e. when the failure domain is smaller than the half-space of FORM.
This formula is asymptotic:
its relative error tends to zero
when $\beta$ tends to infinity,
and it requires $\beta\kappa_i>-1$.
When the origin lies in the failure domain,
SORM also applies this formula to the complementary event
and returns one minus the result.

[OT_SORM_Settings][gemseo.uncertainty.reliability.openturns.sorm_settings.OT_SORM_Settings]
also offers two other approximations of the SORM probability,
by Hohenbichler and by Tvedt.

FORM evaluates the limit state function at each iteration of the optimization algorithm,
and also its gradient
when this algorithm uses gradients,
e.g. [OTAbdoRackwitz][gemseo.uncertainty.reliability.openturns.optimizer.OTAbdoRackwitz];
the default one,
[OTCobyla][gemseo.uncertainty.reliability.openturns.optimizer.OTCobyla],
uses no gradient.
SORM also needs the Hessian of the limit state function at the design point.
Their cost depends on the number of inputs and on the convergence of the optimization algorithm,
typically tens to hundreds of evaluations of the model,
but not on the probability of the event.
Their cost does not grow
when the event becomes rarer,
but they have limits:

- When the failure domain has several design points,
  FORM and SORM only capture the one they find,
  and Multi-FORM,
  which looks for several design points,
  is a better choice.
- When the event is the union or the intersection of elementary events,
  System FORM, the only algorithm accepting such an event,
  combines the FORM approximations of the elementary events.
- When the limit state is far from a hyperplane or a paraboloid,
  the approximation can be wrong,
  and the error is not quantified:
  a sampling algorithm is then preferable.

### Importance factors { #concept-importance-factors }

The direction cosines $\alpha=\xi^*/\beta$
give the direction of the design point in the standard space.
They satisfy $\sum_{i=1}^d\alpha_i^2=1$.
When the inputs are independent,
$\alpha_i^2$ is the share of the input $i$ in the position of the design point;
otherwise,
each component $\xi_i$ depends on several inputs.
The squares $\alpha_i^2$ are the classical importance factors.
When the inputs are independent,
they indicate which inputs drive the event;
when they are dependent,
the elliptical importance factors below,
defined input by input,
are more relevant.

Three kinds of importance factors are available:

| Factor       | Definition                         | Space            |
|--------------|------------------------------------|------------------|
| `classical`  | $\alpha_i^2=(\xi_i^*)^2/\beta^2$   | standard space   |
| `elliptical` | $(y_i^*)^2/\lVert y^*\rVert^2$     | elliptical space |
| `physical`   | $s_i^2/\lVert s\rVert^2$           | physical space   |

The elliptical space is the one where each input is transformed separately,
before the dependence is removed.
The design point is there $y^*$,
with $y_i^*=\Psi^{-1}(F_i(u_i^*))$,
where $F_i$ is the cumulative distribution function of $U_i$
and $\Psi$ the univariate standard cumulative distribution function
of the family of the copula when it is elliptical,
and $\Phi$ otherwise.
The physical sensitivity $s_i=\partial\lVert T(u)\rVert/\partial u_i$ at $u=u^*$
is the partial derivative of the distance to the origin in the standard space,
whose value at $u^*$ is the Hasofer-Lind reliability index,
with respect to the input $i$.
The classical and elliptical factors are the squares of the co-factors of the design point in their space,
and the physical ones the normalized squares of the physical sensitivities,
so that each kind sums to one.
When the inputs are independent,
the classical and elliptical importance factors are equal.
The physical importance factors depend on the units of the inputs,
so they only compare inputs expressed in the same unit.
These definitions follow the documentation of
[AnalyticalResult.getImportanceFactors](https://openturns.github.io/openturns/latest/user_manual/_generated/openturns.AnalyticalResult.html)
in OpenTURNS.

They are available in
[FORMResult.importance_factors][gemseo.uncertainty.reliability.openturns.form_result.FORMResult.importance_factors].
[FORMAnalysis][gemseo.uncertainty.sensitivity.form.FORMAnalysis]
uses them as [sensitivity indices][concept-form-analysis].
They come at no extra cost with FORM,
but they inherit its linearization of the limit state at the design point.
Global reliability-oriented sensitivity indices,
such as the [Sobol' indices of a rare event][concept-rosobol-analysis],
need more evaluations of the model
but do not rely on this linearization.

## Sampling methods { #concept-reliability-sampling }

These methods estimate the probability from samples of the inputs.

### Crude Monte Carlo { #concept-reliability-crude-monte-carlo }

The MC estimator $\hat{P}_N$ of $\mathbb{P}[E]$ built from $N$ samples
is unbiased,
makes no assumption on the limit state
and comes with an asymptotic confidence interval.
Its coefficient of variation,
i.e. its standard deviation divided by $P=\mathbb{P}[E]$,
is $\sqrt{(1-P)/(NP)}\approx 1/\sqrt{NP}$
when $P$ is small,
so dividing it by 10 requires 100 times more samples.
Reaching a coefficient of variation of $10^{-m}$ for a probability $P\approx 10^{-n}$
therefore requires $N\approx 10^{2m+n}$ samples:
a coefficient of variation of 10 % ($m=1$) for a probability of $10^{-4}$ ($n=4$)
needs about $10^6$ evaluations of the model.
This is why alternatives to crude MC exist.

### Importance sampling { #concept-importance-sampling }

Importance sampling (IS) draws the samples $u_1,\ldots,u_N$
from an auxiliary density $h$ that puts more weight on the failure domain,
and corrects the bias with the likelihood ratio $f_U/h$:

$$\hat{P}^{\mathrm{IS}}_N=\frac{1}{N}\sum_{i=1}^N \mathbb{1}_{\mathcal{E}}(u_i)\,\frac{f_U(u_i)}{h(u_i)}.$$

Like the MC estimator,
it is unbiased,
provided that $h$ is positive wherever $\mathbb{1}_{\mathcal{E}} f_U$ is,
and comes with an asymptotic confidence interval.
Its variance is much smaller than the one of the MC estimator
when $h$ is close to the density of $U$ conditioned on the event,
but it can be much larger
when $h$ is small on a part of the failure domain,
and the estimator is biased
when $h$ vanishes there.
For extremely small probabilities,
the number of samples can remain high.

FORM-based importance sampling (IS-FORM)
uses the density of $\mathcal{N}(\xi^*, I_d)$ in the standard space,
centered on the design point.
For a linear limit state,
half of its samples fall in the event,
instead of a fraction $\mathbb{P}[E]$ of the MC samples.
When the failure domain has several design points,
this density ignores all of them but one,
and the estimate can be poor.
The non-parametric adaptive IS and the cross-entropy IS
build $h$ iteratively from samples
and do not need a design point.

![Monte Carlo and IS-FORM samples in the standard space](figs/reliability_importance_sampling.png)

The figure compares 200 samples of each estimator for the event of the previous figure:
almost none of the MC samples fall in the event,
whereas the IS-FORM samples gather around the design point,
and nearly half of them fall in the event.

### Subset sampling { #concept-subset-sampling }

Subset sampling [@AuBeck2001] writes the event $E$
as the last of nested events $E_1\supset E_2\supset\cdots\supset E_m=E$,
defined by intermediate thresholds on the limit state function,
so that

$$\mathbb{P}[E]=\mathbb{P}[E_1]\prod_{k=2}^{m}\mathbb{P}[E_k\mid E_{k-1}].$$

Each factor but the last one is a moderate probability,
set by the setting `target_probability` of
[OT_SubsetSampling_Settings][gemseo.uncertainty.reliability.openturns.subset_sampling_settings.OT_SubsetSampling_Settings]
(by default, the one of OpenTURNS),
by choosing the threshold of each $E_k$ as the matching empirical quantile of the samples of level $k$;
the last factor is estimated from the samples of the last level.
The samples of the first level are drawn by MC,
and those of the next levels are samples of $U$ conditioned on $E_{k-1}$,
drawn by a Markov chain Monte Carlo (MCMC) algorithm.

Subset sampling makes no assumption on the limit state,
and for a given coefficient of variation,
its number of evaluations grows like a power of $\log(1/\mathbb{P}[E])$ [@AuBeck2001]
instead of $1/\mathbb{P}[E]$.
Its estimator is only asymptotically unbiased,
because the intermediate thresholds are estimated from the samples
and the estimates of the conditional probabilities are correlated,
as the Markov chains of a level start from the samples of the previous one.
The correlation of the MCMC samples within a level increases the variance of the estimator.
As $E\subset E_k$,
the probability $\mathbb{P}[E_k]$ reached after $k$ steps is an upper bound of $\mathbb{P}[E]$;
the setting `minimum_probability` makes the analysis raise an error
when the estimate of $\mathbb{P}[E_k]$ falls below this value,
which tells that $\mathbb{P}[E]$ is below it too,
but returns no estimate of $\mathbb{P}[E]$.

## Choosing an estimator { #concept-reliability-estimators }

The following table compares the reliability methods,
where $P\approx 10^{-n}$ is the probability to estimate
and $10^{-m}$ is the target coefficient of variation of the estimate.

| Method               | Evaluations                                             | Assumption                                          | Best for                                    |
|----------------------|---------------------------------------------------------|-----------------------------------------------------|---------------------------------------------|
| Sampling             | about $10^{2m+n}$                                       | none                                                | $n$ up to about 3, or a cheap model         |
| Importance sampling  | far fewer than $10^{2m+n}$, plus the adaptation or FORM | a good auxiliary density                            | a rare event                                |
| Directional sampling | a root search per direction                             | a simple failure domain                             | a moderate dimension                        |
| Subset sampling      | about $10^{2m}$ times a power of $n$                    | none                                                | a very rare event, a high dimension         |
| Approximation        | tens to hundreds, whatever $m$                          | a limit state close to a hyperplane or a paraboloid | an expensive model, a first estimate        |

These methods correspond to the following settings in GEMSEO:

- **Sampling:**
  MC with [OT_MC_Settings][gemseo.uncertainty.reliability.openturns.mc_settings.OT_MC_Settings],
  Latin hypercube sampling (LHS) with [OT_LHS_Settings][gemseo.uncertainty.reliability.openturns.lhs_settings.OT_LHS_Settings],
  and quasi-Monte Carlo (QMC) sequences with
  [OT_Sobol_Settings][gemseo.uncertainty.reliability.openturns.sobol_settings.OT_Sobol_Settings],
  [OT_Halton_Settings][gemseo.uncertainty.reliability.openturns.halton_settings.OT_Halton_Settings],
  [OT_Reverse_Halton_Settings][gemseo.uncertainty.reliability.openturns.reverse_halton_settings.OT_Reverse_Halton_Settings],
  [OT_Faure_Settings][gemseo.uncertainty.reliability.openturns.faure_settings.OT_Faure_Settings]
  and [OT_Haselgrove_Settings][gemseo.uncertainty.reliability.openturns.haselgrove_settings.OT_Haselgrove_Settings].
- **Importance sampling:**
  IS-FORM with [OT_IS_FORM_Settings][gemseo.uncertainty.reliability.openturns.is_form_settings.OT_IS_FORM_Settings],
  the non-parametric adaptive IS [@MorioBalesdent2015] with
  [OT_IS_NA_Settings][gemseo.uncertainty.reliability.openturns.is_na_settings.OT_IS_NA_Settings],
  which uses a kernel density estimate and suits a moderate dimension,
  and the standard space cross-entropy IS [@RubinsteinKroese2004] with
  [OT_IS_SPCE_Settings][gemseo.uncertainty.reliability.openturns.is_spce_settings.OT_IS_SPCE_Settings].
- **Directional sampling** [@Bjerager1988]:
  [OT_DirectionalSampling_Settings][gemseo.uncertainty.reliability.openturns.directional_sampling_settings.OT_DirectionalSampling_Settings].
- **Subset sampling:**
  [OT_SubsetSampling_Settings][gemseo.uncertainty.reliability.openturns.subset_sampling_settings.OT_SubsetSampling_Settings].
- **Approximation:**
  FORM with [OT_FORM_Settings][gemseo.uncertainty.reliability.openturns.form_settings.OT_FORM_Settings],
  SORM with [OT_SORM_Settings][gemseo.uncertainty.reliability.openturns.sorm_settings.OT_SORM_Settings],
  Multi-FORM with [OT_MultiFORM_Settings][gemseo.uncertainty.reliability.openturns.multi_form_settings.OT_MultiFORM_Settings]
  and System FORM,
  the only algorithm accepting a system event,
  with [OT_SystemFORM_Settings][gemseo.uncertainty.reliability.openturns.system_form_settings.OT_SystemFORM_Settings].
  With the default optimizer,
  they need no gradient.

MC, LHS, the QMC sequences, IS-FORM and directional sampling iterate
until the coefficient of variation of the estimate falls below `maximum_coefficient_of_variation`,
0.1 by default,
until its standard deviation falls below `maximum_standard_deviation`,
which is disabled by default,
or until the number of iterations reaches `maximum_outer_sampling`,
1000 by default.
Each iteration evaluates the model once for MC, LHS, the QMC sequences and IS-FORM,
so a coefficient of variation of $10^{-m}$ needs `maximum_outer_sampling` of about $10^{2m+n}$ for MC,
whereas an iteration of directional sampling runs a root search
along one or several directions;
for a better accuracy,
lower the first criterion and raise the last one.
Subset sampling and the adaptive importance sampling algorithms,
i.e. the non-parametric adaptive IS and the cross-entropy IS,
have no such criteria:
`maximum_outer_sampling` is their number of samples per level,
so raise it to reduce their coefficient of variation.
The [ReliabilityResult][gemseo.uncertainty.reliability.result.ReliabilityResult] they return
only holds the estimated probability;
its coefficient of variation, standard deviation and confidence interval
come from the result of OpenTURNS stored in
[raw_result][gemseo.uncertainty.reliability.result.ReliabilityResult.raw_result],
e.g. `raw_result.getCoefficientOfVariation()`
and `raw_result.getProbabilityDistribution().computeBilateralConfidenceInterval(0.95)`
for an asymptotic 95 % confidence interval,
based on a normal approximation,
which is reliable only when the coefficient of variation is small.

A few guidelines help to choose:

- If the probability is not small,
  or the model is cheap,
  use sampling.
  LHS and the QMC sequences draw one point per iteration in GEMSEO,
  so their variance is the one of crude MC,
  and they also need about $10^{2m+n}$ samples when $P$ is small.
- If the model is expensive
  and a rough estimate is enough,
  use FORM,
  and use its importance factors to understand the event.
- If the probability is a few percent or less
  and the estimate must come with a confidence interval,
  use [importance sampling][concept-importance-sampling],
  starting with IS-FORM
  when FORM finds the design point easily
  and the failure domain has a single design point.
- If the limit state is strongly non-linear,
  or the dimension is high,
  and the probability is very small,
  use [subset sampling][concept-subset-sampling].
- Use FORM or SORM as a first step,
  then check the result with a sampling or importance sampling algorithm.

## Reliability scenario { #concept-reliability-scenario }

A [ReliabilityScenario][gemseo.uncertainty.reliability.scenario.ReliabilityScenario]
takes the disciplines and a [RandomSpace][gemseo.space.random.RandomSpace].
The event variables are created with
[get_event_variables()][gemseo.uncertainty.reliability.scenario.ReliabilityScenario.get_event_variables],
the events are registered with
[add_event()][gemseo.uncertainty.reliability.scenario.ReliabilityScenario.add_event],
and the scenario is executed with the settings of an algorithm,
e.g. [OT_FORM_Settings()][gemseo.uncertainty.reliability.openturns.form_settings.OT_FORM_Settings].
It returns the map from an event name to its
[ReliabilityResult][gemseo.uncertainty.reliability.result.ReliabilityResult],
whose attribute
[probability][gemseo.uncertainty.reliability.result.ReliabilityResult.probability]
is the estimated probability.
The results of FORM and SORM are
[FORMResult][gemseo.uncertainty.reliability.openturns.form_result.FORMResult] objects,
which add the design point, the importance factors
and the Hasofer-Lind reliability index $\beta$
in [reliability_index][gemseo.uncertainty.reliability.openturns.form_result.FORMResult.reliability_index].
The results of Multi-FORM and System FORM are
[MultiFORMResult][gemseo.uncertainty.reliability.openturns.multi_form_result.MultiFORMResult] objects,
which add the FORM result of each design point
and the generalized reliability index $\beta_g$
in [reliability_index][gemseo.uncertainty.reliability.openturns.multi_form_result.MultiFORMResult.reliability_index].

The whole API is described in [gemseo.uncertainty.reliability][gemseo.uncertainty.reliability].
For a general overview of structural reliability,
see [@Lemaire2009], [@DitlevsenMadsen1996] or [@MelchersBeck2018].

## Going further

!!! explanations
    - [Uncertainty propagation][concept-uncertainty-propagation]
    - [Sensitivity analysis][concept-sensitivity-analysis]

!!! how-to
    - [Define an event][define-an-event]
    - [Run a reliability analysis][run-a-reliability-analysis]

!!! note
    To optimize a design under a reliability constraint,
    the plugin `gemseo-umdo` offers constraints expressed as margins,
    i.e. $\mathbb{E}[g]+\kappa\,\mathbb{S}[g]$,
    or as probabilities, i.e. $\mathbb{P}[g\geq\epsilon]$,
    estimated by sampling,
    where, following the notation of gemseo-umdo,
    $g$ is a constraint whose event of interest is $g\geq\epsilon$,
    and $\kappa$ is a factor, not a curvature;
    see [its documentation](https://gemseo.gitlab.io/dev/gemseo-umdo/latest/).
    A margin controls the spread of a constraint,
    not its probability of failure:
    with $\kappa>0$ set to a quantile of the standard normal distribution,
    the margin constraint $\mathbb{E}[g]+\kappa\,\mathbb{S}[g]\leq\epsilon$
    guarantees the target probability
    when the constraint is normally distributed,
    but not in general;
    for any distribution with a finite variance,
    [Cantelli's inequality](https://en.wikipedia.org/wiki/Cantelli%27s_inequality)
    only guarantees the conservative bound $\mathbb{P}[g\geq\epsilon]\le 1/(1+\kappa^2)$,
    which needs a much larger $\kappa$.
    For small probabilities,
    decoupling methods such as
    the sequential optimization and reliability assessment (SORA) method [@DuChen2004]
    check each constraint at a pessimistic value of the uncertain inputs,
    found by an inverse FORM analysis,
    so that the FORM probability of failure does not exceed the target,
    and alternate deterministic optimizations with updates of these values.
