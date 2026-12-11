---
reading_time: true
complexity: beginner
description: "A post-processor turns the evaluation history of a solved optimization problem into figures, from memory or from disk, to analyze convergence, constraints, design space and sensitivities."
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

# Post-processors { #concept-post-processor }

A *post-processor* plots the evaluation history
of a solved [OptimizationProblem][gemseo.optimization.problem.OptimizationProblem]
to check the convergence of the optimizer,
the constraints active at the optimum
or the influence of the design variables on the objective.
When a DOE algorithm solves the problem,
the history holds the sampled designs
and the post-processors explore them,
e.g. the relations between the design variables and the functions
or the trade-offs between objectives.

Post-processing only reads the stored history,
right after the execution
or later from an HDF5 file,
and, with one exception described below,
does not evaluate the disciplines again.

```mermaid
flowchart LR
    S["MDOScenario"] -- "formulation" --> P["OptimizationProblem"]
    H["HDF5 file"] --> P
    P --> D["OptimizationDataset"]
    C["Data built by hand<br/>(e.g. from a CSV file)"] --> D
    D --> PP(["Post-processor"])
    ST["Settings"] --> PP
    PP --> F["Figures<br/>(screen, files)"]
```

## Running a post-processor { #concept-post-processor-execution }

Every post-processor has a [settings][settings-user-guide] model
named after it:
[OptHistoryView_Settings][gemseo.post.opt_history_view_settings.OptHistoryView_Settings]
configures [OptHistoryView][gemseo.post.opt_history_view.OptHistoryView],
[BasicHistory_Settings][gemseo.post.basic_history_settings.BasicHistory_Settings]
configures [BasicHistory][gemseo.post.basic_history.BasicHistory],
and so on.
Passing a settings model is enough to select the post-processor,
so its class never has to be imported.
[Animation][gemseo.post.animation.Animation] is the exception:
its settings take the post-processor to animate,
which has to be built first.

The method [post_process()][gemseo.scenario.mdo.MDOScenario.post_process]
of an [MDOScenario][gemseo.scenario.mdo.MDOScenario]
and the function [execute_post()][gemseo.execute_post]
take such a settings model
and return the post-processor,
which gives access to the figures.
[execute_post()][gemseo.execute_post] also accepts an
[OptimizationProblem][gemseo.optimization.problem.OptimizationProblem],
an [OptimizationDataset][gemseo.dataset.optimization_dataset.OptimizationDataset]
or the path to an HDF5 file.
Both rely on the [PostFactory][gemseo.post.factory.PostFactory],
whose singleton `post_factory` of `gemseo.post` can also be used directly.

!!! how-to
    - [Post-process a scenario][post-process-a-scenario]
    - [Post-process an OptimizationProblem][post-process-an-optimizationproblem]

## What is post-processed { #concept-post-processor-data }

The evaluation history of an
[OptimizationProblem][gemseo.optimization.problem.OptimizationProblem]
is stored in its [Database][concept-database].
Before plotting,
the post-processor converts it into an
[OptimizationDataset][gemseo.dataset.optimization_dataset.OptimizationDataset],
which splits the entries into design variables, objectives, constraints
and observables,
and carries the information needed to interpret them,
such as the design space and whether the objective is maximized.

The data can therefore come from
an [MDOScenario][gemseo.scenario.mdo.MDOScenario],
whose optimization problem is built by its [formulation][concept-mdo-formulations],
an [OptimizationProblem][gemseo.optimization.problem.OptimizationProblem]
solved by an optimizer or a DOE algorithm,
an HDF5 file written by the method
[to_hdf()][gemseo.scenario.mdo.MDOScenario.to_hdf]
of an [MDOScenario][gemseo.scenario.mdo.MDOScenario]
or [to_hdf()][gemseo.optimization.problem.OptimizationProblem.to_hdf]
of an [OptimizationProblem][gemseo.optimization.problem.OptimizationProblem],
or an [OptimizationDataset][gemseo.dataset.optimization_dataset.OptimizationDataset]
built from data produced outside GEMSEO.

A few post-processors need the
[OptimizationProblem][gemseo.optimization.problem.OptimizationProblem]
itself and not only its dataset:
[Animation][gemseo.post.animation.Animation],
which replays the database iteration after iteration,
and [GradientSensitivity][gemseo.post.gradient_sensitivity.GradientSensitivity]
with `compute_missing_gradients=True`,
which evaluates the gradients missing from the database.
The latter needs the functions of the problem,
so it computes nothing for a problem loaded from an HDF5 file.

!!! info "Only stored functions can be plotted"
    The database stores the design variables
    and the values of the functions attached to the problem:
    objective, constraints and observables.
    To plot another output of a discipline,
    such as a coupling variable,
    declare it as an observable
    with [add_observable()][gemseo.scenario.mdo.MDOScenario.add_observable]
    *before* the execution.

Some post-processors read the gradients of the functions
(see the [catalog][concept-post-processor-catalog]).
The database stores them
when the optimizer is gradient-based
or when the setting `eval_jac` of the DOE algorithm is `True`.
An [OptimizationDataset][gemseo.dataset.optimization_dataset.OptimizationDataset]
must contain them as columns;
[to_dataset()][gemseo.optimization.problem.OptimizationProblem.to_dataset]
adds them with `export_gradients=True`.

!!! how-to
    - [Save a scenario for post-processing][save-a-scenario-for-post-processing]
    - [Save an OptimizationProblem for post-processing][save-an-optimizationproblem-for-post-processing]
    - [Post-process an HDF5 file][post-process-an-hdf5-file]
    - [Post-process a CSV file][post-process-a-csv-file]
    - [Post-process an OptimizationDataset][post-process-an-optimizationdataset]

## Common settings { #concept-post-processor-settings }

All the post-processors share the settings of
[BasePostSettings][gemseo.post.core.base_post_settings.BasePostSettings].
By default,
a post-processor saves its figures in the current working directory
and does not display them;
`save` and `show` change this behaviour.
The setting `use_best_iteration_history` replaces the iteration history
by the best iteration history,
where each iteration holds the best feasible design found so far,
or the least infeasible one when no design is feasible.

??? note "Names of the saved files"
    By default,
    the file is named after the post-processor in snake case
    with the extension `png`,
    and `file_path`, `directory_path`, `file_name` and `file_extension` change it.
    A post-processor producing several figures
    adds the name of each figure to the file name,
    or its number when the figure has no name.

Many post-processors also have the setting `use_standardized_objective`.
An optimizer always minimizes;
when the objective $f$ is to be maximized,
the problem minimizes the *standardized objective* $-f$
and the database stores the values of $-f$.
By default,
the figures show this standardized objective, named `-f`;
set `use_standardized_objective=False`
to show the original objective $f$ instead.

## Figures { #concept-post-processor-figures }

A post-processor stores its figures in the dictionary
[figures][gemseo.post.core.base_post.BasePost.figures],
indexed by figure name,
or by `"1"`, `"2"`, ... for the figures without a name.
[output_file_paths][gemseo.post.core.base_post.BasePost.output_file_paths]
lists the files it wrote.

Most of these figures are matplotlib figures,
which can be customized with the matplotlib API
(titles, labels, annotations, ...).
[BasicHistory][gemseo.post.basic_history.BasicHistory]
and [ConstraintRadar][gemseo.post.constraint_radar.ConstraintRadar]
are exceptions:
their figures are [dataset plots][concept-dataset-visualization],
whose own attribute
[figures][gemseo.post.dataset.base.BaseDatasetPlot.figures]
lists the matplotlib figures.
To customize the figures before they are saved or displayed,
set `save=False` and `show=False`,
then save or display them yourself.
The figure of [BasicHistory][gemseo.post.basic_history.BasicHistory]
can also be rendered as an interactive HTML page through plotly
by setting `file_extension="html"`;
its dataset plot then holds a plotly figure.

!!! how-to
    - [Customize a post-processing figure with matplotlib][customize-a-post-processing-figure-with-matplotlib]

## Catalog { #concept-post-processor-catalog }

The post-processors of the
[gemseo.post][gemseo.post] package
are grouped below by the question they answer;
expand a question to see the post-processors answering it.
The column *Gradients* indicates
the post-processors requiring the gradients in the database.

??? question "How did the algorithm progress?"

    | Post-processor | What it shows | Gradients |
    |---|---|---|
    | [BasicHistory][gemseo.post.basic_history.BasicHistory] | The history of selected objective, constraint and observable functions. | No |
    | [ObjConstrHist][gemseo.post.obj_constr_hist.ObjConstrHist] | The objective history over the history of the maximum constraint, colored by feasibility. | No |
    | [OptHistoryView][gemseo.post.opt_history_view.OptHistoryView] | The histories of the design variables, of the distance to the best design, of the objective and of the constraints. | No |
    | [HessianHistory][gemseo.post.hessian_history.HessianHistory] | The history of the diagonal of an approximation of the Hessian matrix. | Yes |
    | [Animation][gemseo.post.animation.Animation] | An animated GIF of another post-processor, iteration after iteration. | No |

??? question "Which constraints are active or violated?"

    | Post-processor | What it shows | Gradients |
    |---|---|---|
    | [ConstraintsHistory][gemseo.post.constraints_history.ConstraintsHistory] | One history plot per constraint, with its feasible and infeasible zones. | No |
    | [ConstraintRadar][gemseo.post.constraint_radar.ConstraintRadar] | The constraint values at a given iteration on a radar chart. | No |

??? question "How do the variables and functions relate to each other?"

    | Post-processor | What it shows | Gradients |
    |---|---|---|
    | [ScatterPlotMatrix][gemseo.post.scatter_plot_matrix.ScatterPlotMatrix] | The scatter plots of the pairs of design variables, or of the variables and functions selected with `variable_names`. | No |
    | [ParallelCoordinates][gemseo.post.parallel_coordinates.ParallelCoordinates] | The evaluated designs on parallel coordinates, colored by objective value. | No |
    | [Correlations][gemseo.post.correlations.Correlations] | The scatter plots of the pairs of variables whose correlation exceeds a threshold. | No |
    | [SOM][gemseo.post.som.SOM] | A self-organizing map clustering the designs on a 2D grid [@kohonen2001self]. | No |

??? question "What are the trade-offs between objectives?"

    | Post-processor | What it shows | Gradients |
    |---|---|---|
    | [ParetoFront][gemseo.post.pareto_front.ParetoFront] | The Pareto front of a multi-objective problem. | No |

??? question "Which design variables influence the functions most?"

    | Post-processor | What it shows | Gradients |
    |---|---|---|
    | [GradientSensitivity][gemseo.post.gradient_sensitivity.GradientSensitivity] | The derivatives of the objective, constraints and observables at a given iteration. | Yes |
    | [VariableInfluence][gemseo.post.variable_influence.VariableInfluence] | The first-order influence of each design variable on a function, between the initial and the optimal designs. | Yes |
    | [QuadApprox][gemseo.post.quad_approx.QuadApprox] | A quadratic approximation of a function built from its gradient history, and its cuts. | Yes |

??? question "Is the optimum robust?"

    | Post-processor | What it shows | Gradients |
    |---|---|---|
    | [Robustness][gemseo.post.robustness.Robustness] | The boxplots of the functions when the optimal design variables follow a normal distribution, from the means and variances of quadratic models built from the gradient history. | Yes |

??? question "What does the optimal topology look like?"

    | Post-processor | What it shows | Gradients |
    |---|---|---|
    | [TopologyView][gemseo.post.topology_view.TopologyView] | The material distribution of a 2D [topology optimization][concept-topology-optimization] problem. | No |

!!! how-to
    - [Algorithms for post-processings][algorithms-for-post-processings]:
      examples of the post-processors.

## Plotting other data { #concept-post-processor-datasets }

The post-processors are dedicated to the history of an optimization problem.
They do not accept an [evaluation scenario][concept-evaluation] yet,
although some of them would make sense for it,
such as those relating the variables and the functions.
Its input and output samples,
the samples used to train a surrogate model
and any other data stored in a [Dataset][concept-dataset]
can be plotted with the [dataset plots][concept-dataset-visualization]
of the subpackage `gemseo.post.dataset`,
e.g. [PairPlot][gemseo.post.dataset.pair_plot.PairPlot],
[ParallelCoordinates][gemseo.post.dataset.parallel_coordinates.ParallelCoordinates]
or [Lines][gemseo.post.dataset.lines.Lines].

## Adding a post-processor { #concept-post-processor-extension }

A new post-processor derives from
[BasePost][gemseo.post.core.base_post.BasePost]
and implements the method `_plot()`,
which creates the figures from the
[OptimizationDataset][gemseo.dataset.optimization_dataset.OptimizationDataset];
[BasePost][gemseo.post.core.base_post.BasePost] saves and displays them.
Its class attribute `settings_class` is its settings model,
deriving from
[BasePostSettings][gemseo.post.core.base_post_settings.BasePostSettings].
The [PostFactory][gemseo.post.factory.PostFactory]
finds it like any other feature
(see [Extensibility][extensibility]
for the name of the settings model and the discovery of the feature),
so that its settings model can be passed to
[execute_post()][gemseo.execute_post]
and [post_process()][gemseo.scenario.mdo.MDOScenario.post_process].

## Going further { #concept-post-processor-going-further }

!!! explanations
    - [Database][concept-database]:
      the evaluation history read by the post-processors.
    - [Dataset][concept-dataset]:
      the structure the post-processors plot
      and its own visualization tools.
    - [Optimization problem][concept-optimization-problem]:
      the problem whose history is post-processed.
    - [Scenario types][concept-scenario-types]:
      the scenarios producing this history.

!!! how-to
    - [How-to post-process][how-to-post-process]
    - [Algorithms for post-processings][algorithms-for-post-processings]
