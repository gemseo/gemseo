<!--
 Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

 This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
 International License. To view a copy of this license, visit
 http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
 Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

# SPDD Analysis: Decoding the Catalog Variables into their Properties

> **GitLab issue [#2135](https://gitlab.com/gemseo/dev/gemseo/-/work_items/2135)**
> — "Decode the catalog and discrete variables into their numerical properties".
>
> This story **builds on** the catalog variables of issue
> [#1791](https://gitlab.com/gemseo/dev/gemseo/-/work_items/1791)
> (`spdd/analysis/GGQPA-1791-202609021546-[Analysis]-catalog-variables.md`),
> on the weighted combination of the properties
> ([!2921](https://gitlab.com/gemseo/dev/gemseo/-/merge_requests/2921), merged)
> and on the one-hot encoding of issue
> [#2050](https://gitlab.com/gemseo/dev/gemseo/-/work_items/2050)
> ([!2924](https://gitlab.com/gemseo/dev/gemseo/-/merge_requests/2924), merged).
>
> It is delivered by twelve stacked merge requests, !2929 to !2940.
> This document gives the design they share and explains how the work is split.
> The merge requests give the details.

## Original Business Requirement

> A catalog variable lets GEMSEO choose an alternative among several,
> for example a material among aluminium, steel and titanium.
> Each alternative has numerical properties,
> for example `young_modulus` and `density`.
> The disciplines need these properties, not the label of the alternative.
>
> A DOE must try the alternatives themselves.
> A gradient-based optimizer must move continuously between the alternatives,
> then return a true alternative of the catalog.

Before this story, a catalog variable could not be used in a scenario.
No algorithm accepted it.
The formulations MDF, BiLevel and DisciplinaryOpt removed it from the design space without error,
because its name is the input of no discipline.

The example used in this document:

| Label | Position | `young_modulus` (GPa) | `density` (kg/m³) |
|---|---:|---:|---:|
| aluminium | 0 | 70 | 2700 |
| steel | 1 | 210 | 7800 |
| titanium | 2 | 110 | 4500 |

What the user writes does not change:

```python
materials = Catalog(
    properties={"young_modulus": [70, 210, 110], "density": [2700, 7800, 4500]},
    labels=["aluminium", "steel", "titanium"],
)
design_space.add_catalog_variable("material", materials, value="steel")
scenario = MDOScenario([beam], design_space, formulation_settings=MDF_Settings())
```

The discipline `beam` declares `young_modulus` and `density` in its input grammar.
It does not know the catalog.

## Domain Concept Identification

### Existing Concepts (from codebase)

- **`Catalog`** (`space/catalog/catalog.py`):
  a table of alternatives, with labels and properties.
  `Catalog.compute_weighted_properties(weights, normalize, compute_jacobian)`
  gives the weighted mean of the properties and its Jacobian with respect to the weights.
- **`CatalogVariable`** (`space/variable/`):
  a design variable whose value is the position of an alternative;
  the user reads and writes its label.
- **`DiscreteVariable`**: a design variable taking its values in a finite set.
  An encoded discrete variable is handled as a catalog with one property.
- **`SpaceOneHotEncoding`** (`space/encoding/one_hot.py`):
  replaces a catalog or discrete variable by one weight per alternative.
- **`DisciplineAdapter`** (`core/function/discipline_adapter.py`):
  turns a design vector into the input data of a discipline,
  and the discipline into a function of the problem.
  It already decodes the label of a categorical variable.
- **The driver** (`core/algorithm/base_driver_library.py`):
  turns the problem of the user into the working problem on which the algorithm iterates
  (relaxation, normalization).

### New Concepts Required

- **Fed input**: a discipline input fed by a catalog variable.
  A catalog variable feeds a discipline when a numerical property of its catalog
  is in the input grammar of the discipline.
  If the name of the variable is itself an input, the discipline receives the label, as before.
- **Lookup mode** of the adapter:
  the position of the alternative gives the properties of this alternative.
  It is exact and has no derivative.
- **Weights mode** of the adapter:
  the weights give the weighted mean of the properties, with an analytic Jacobian.
- **Encoded problem**: the problem of the user where each encoded variable is replaced by its weights,
  in physical units.
  The driver creates it at run time, only when it encodes.
- **Encoded function**: a function of the user problem evaluated on the weights.
- **Property observables**: the interpolated properties,
  stored in the database of the encoded problem.

### Conceptual Relationships

```text
                 without encoding
user problem ───────────────────────────────────────────► working problem
(material = label)                                         (relaxed, normalized)

                 with encoding
user problem ──► encoded problem ──────────────────────► working problem
(material = label)  (material_weights = 3 weights,        (weights in [0, 1],
                     physical units)                       normalized)
```

For the driver there are still two problems: an original problem and a working problem.
With encoding, the original problem is the encoded problem.

### Key Business Rules

1. **No decoding discipline.**
   The adapter converts the design vector into properties just before calling the discipline.
   The processes built by the formulations, the XDSM and the N2 do not change.
2. **Lookup mode.**
   Position 1 gives `young_modulus = 210` and `density = 7800`.
   A DOE uses this mode: each point it tries is a true alternative.
3. **Weights mode.**
   With $P$ the matrix of the properties (alternatives × properties) and $w$ the weights,
   $p = P^T w / \sum w$ and $\partial p / \partial w_k = (P_k - p) / \sum w$.
   The weights (0.2, 0.5, 0.3) give 152 GPa and 5790 kg/m³.
   The block of the Jacobian with respect to the weights is
   $\sum_{prop} J_{out, prop} \, \partial p_{prop} / \partial w$.
4. **The decision is made at the boundaries of the run.**
   The weights are never rounded to an alternative during the run:
   the functions would be flat in the weights and their gradient would be zero.
5. **History.**
   The mandatory history of a run is stored after the encoding
   and before the relaxation and the normalization.
6. **Final point.**
   The converged point is projected onto the alternative with the largest weight.
   The user problem is evaluated at the decoded start point and at this projected point.
   The user result is the best of the two;
   its label is written in the design space of the user.
7. **Entry point.**
   The driver setting `encode_catalog_variables=True` asks for the encoding.
8. **One error for ambiguous setups.**
   The formulation raises one `ValueError` listing every problem:
   a fed property that is also a design variable,
   an input fed by several catalog variables,
   a fed property that is also an output of the top level,
   a catalog variable removed while it feeds an input.
   The last case protects the formulations of the plugins.

## Use Cases

### UC-1: DOE on a catalog variable

The user runs a `DOEScenario` with MDF on the example.
The DOE samples the positions 0, 1 and 2.
The adapter runs in lookup mode.
The discipline receives the properties of each alternative.
The database of the user holds the labels.

### UC-2: Gradient-based optimization on a catalog variable

The user runs an `MDOScenario` with a gradient-based optimizer and `encode_catalog_variables=True`.
The driver creates the encoded problem on `material_weights`.
The adapter runs in weights mode and gives an analytic gradient.
The algorithm converges to weights, for example (0.1, 0.8, 0.1).
The final point is the alternative with the largest weight, `steel`;
it is written in the design space of the user.

### UC-3: Multi-level formulations

With BiLevel, the scenario adapters exchange the fed properties between the levels.
They pass the properties of a catalog variable of the system level to the sub-scenarios,
and return the properties of a local catalog variable at the optimum of its sub-scenario.
A local catalog variable is encoded by the driver of its sub-scenario.

## Strategic Approach

### Solution Direction

1. **Name resolution.**
   The rule "design variable name = discipline input name" does not hold for a catalog variable.
   One resolution, in the protected module `space/_catalog_input.py`,
   tells which inputs a variable feeds and which variables feed an input.
   The formulations, the adapters, the scenario adapters and the XDSM use it.
2. **Adapter.**
   `DisciplineAdapter` gets the two modes.
   The lookup mode uses the existing `name_to_categorical_variable`;
   the weights mode adds `name_to_weighted_catalog`, from the name of the weights to the catalog.
3. **Functions on weights.**
   Only `FunctionFromDiscipline` and `ConsistencyConstraint` read the layout of the design vector;
   the operations (negation, offset, concatenation) pass it through.
   An `EncodedFunction` sets a context for the duration of each call,
   and these two classes choose their layout from it.
   There is no persistent state,
   which stays safe with exceptions, nested sub-scenarios, parallelism and serialization.
4. **Encoded problem.**
   `create_encoded_problem` builds it from the user problem and the encoding:
   encoded functions, constraints of the encoding (sum of the weights equal to 1),
   observables of the interpolated properties.
5. **Driver.**
   When it encodes, the driver builds the encoded problem,
   then the working problem from it with the existing code.
   At the end, it projects the converged point, evaluates the user problem and builds the user result.

### Where the data go

| Database | Without encoding | With encoding |
|---|---|---|
| user problem | every evaluation, as before | the decoded start point and the projected final point |
| encoded problem | does not exist | every evaluation: the history of the run, with the property observables |
| working problem | optional, as before | optional, as before |

The points tried by the algorithm on the weights match no true alternative,
so they are not stored in the database of the user.
The interpolated properties are named after the property, for example `young_modulus`;
when two encoded variables share a property name, `<variable>_<property>`.

During an encoded run,
only the GEMSEO listeners marked as following the encoded run
(BiLevel, scenario backup, live plot) follow the database of the encoded problem.
A user listener is called for the two points of the user database.

## Breakdown

### Principles

- **Three lots, by capability.**
  Lot A makes a catalog variable usable with a DOE (lookup mode).
  Lot B adds the weights mode of the adapter.
  Lot C connects the driver to the weights mode, for a gradient-based optimizer.
- **Each lot is useful alone.**
  Lot A targets v7.0.0 and delivers DOEs on catalog variables.
  Lots B and C target v7.1.0.
- **No wrong intermediate state.**
  In lot A, the DOE algorithms accept a catalog variable only in the last step (A5).
  Before it, no algorithm accepts a catalog variable, so no intermediate merge can give a wrong result.
  In the same way, the setting `encode_catalog_variables` only arrives in C5,
  when the whole chain exists.
- **One idea per merge request, reviewable in one go.**
  Each step has its own GitLab task, child of #2135, closed by its merge request.
- **One stack.**
  The merge requests !2929 to !2940 form one stack in the order of the table:
  each branch contains the previous one.
  Review the commits after the previous merge request.
- **100 % patch coverage** for each merge request.

### Steps

| Step | Lot | What | Task | MR | Depends on |
|---|---|---|---|---|---|
| 1 | — | `Catalog.compute_weighted_properties` | #2162 | !2921 (merged) | — |
| 2.1 | A1 | Public names of the numerical properties of a catalog; helpers telling which inputs a variable feeds | #2163 | !2929 | !2921 |
| 2.2 | A2 | Adapter, lookup mode: a discipline receives the properties of the chosen alternative | #2164 | !2930 | 2.1 |
| 2.3 | A3 | MDF, DisciplinaryOpt and IDF keep and feed a catalog variable; one error for ambiguous setups; the XDSM edge carries the variable name | #2165 | !2931 | 2.2 |
| 2.4 | A4 | BiLevel and scenario adapters exchange the properties between levels; job scheduler | #2166 | !2932 | 2.3 |
| 2.5 | A5 | DOE algorithms handle catalog variables; docs; changelog | #2167 | !2933 | 2.4 |
| 2.6 | B1 | Adapter, weights mode, with analytic Jacobian | #2168 | !2934 | 2.2 |
| 3.1 | C1 | Masks by space and walkable function tree, without change of behaviour | #2169 | !2935 | — |
| 3.2 | C2 | Additions to the one-hot encoding: where the weights are, which catalog they combine, property observables | #2170 | !2936 | !2924, 2.1 |
| 3.3 | C3 | Functions evaluated on weights (`EncodedFunction`) | #2171 | !2937 | 3.1, 3.2, 2.6 |
| 3.4 | C4 | Encoded problem: constraints, property observables | #2172 | !2938 | 3.3 |
| 3.5 | C5 | Driver: encoded problem, databases, final point; setting `encode_catalog_variables` | #2173 | !2939 | 3.4 |
| 3.6 | C6 | BiLevel listeners, scenario backup and post-processing | #2174 | !2940 | 3.5, 2.4 |

```text
!2921 ─► A1 ─► A2 ─► A3 ─► A4 ─► A5                 lot A, v7.0.0
               │
               └─► B1 ─┐                            lot B, v7.1.0
C1 ────────────────────┤                            lot C, v7.1.0
!2924 ─► C2 ───────────┴─► C3 ─► C4 ─► C5 ─► C6
```

The edges A1 → C2 and A4 → C6 are left out of the drawing; the table gives them.

### Why this order

- **A1 first.**
  The name resolution is used by every later step.
  It changes no behaviour.
- **A2 before A3.**
  The formulations can only keep a catalog variable once the adapter knows how to feed its properties.
- **A3 then A4.**
  The single-level formulations come first; BiLevel adds the exchanges between levels.
- **B1 only depends on A2.**
  The weights mode is a second mode of the same adapter.
- **C1 depends on nothing.**
  It refactors the masks and the function tree without change of behaviour,
  so it can be reviewed in parallel with lot A.
- **C2 to C5 follow the path of an evaluation**, from the inside out:
  the encoding, the functions, the problem, the driver.
- **C6 last.**
  It adapts the users of the database of the user problem (BiLevel, backup, post-processing),
  which only matter once the driver encodes.

### Validation of the design

A throwaway prototype validated the encoded problem before the implementation
(welded beam, MDF and IDF):
the analytic gradient equals the finite differences,
the encoded functions equal the user functions at each vertex,
and the optimizer converges to a label of the catalog.
These criteria are now tests of lot C.

## Out of Scope

- Categorical variables.
- Other interpolation strategies than the weighted mean.
- Several catalog variables sharing a property name.
- The XDSM representation of these variables (#2141, v7.1.0).
- Post-optimal sensitivities through a sub-scenario with an encoded catalog.
- MultiStart, aggregation functions and DOEs on the weights.
- The methods driving the weights to an alternative (penalization, continuation, ...): a later SPDD.

## Risk & Gap Analysis

### Known Limits

- A discipline that reads the label makes every function of its chain
  (MDF, or DisciplinaryOpt with several disciplines) fall back to the decoded point:
  no gradient with respect to the weights, one warning.
- A linear function of an encoded discrete variable falls back too.
- Several samples at once are not supported on the weights.
- The backup of a scenario only holds the start and final points of an encoded run.

### Open Points

- **Entry point.**
  `encode_catalog_variables` is a proposal;
  #1993 (driver settings accepting a `SpaceComposition`) may replace it.
- **Formulations of the plugins.**
  They may intersect the names themselves;
  the error of rule 8 catches a removed catalog variable,
  but an input name outside the grammar may still reach them.

### Technical Risks

- Building an adapter in weights mode adds differentiated inputs to the discipline for good.
- A user who misses the fallback warning gets a zero gradient with respect to the weights.

### Related Tickets

Pre-existing bugs found during this story are filed apart:
the tickets #2142 to #2151,
and #2123 for the post-processors with a categorical variable.
