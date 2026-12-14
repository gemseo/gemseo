<!--
 Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

 This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
 International License. To view a copy of this license, visit
 http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
 Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

# Tree of Functions and Masks Architecture

**Target Audience:** Developers and Maintainers
**Last Updated:** December 2026

This page describes two internal tools of `gemseo.core.function`.
The tree of functions tells what a function built by operations,
e.g. `-f` or `f + g`,
is made of.
The masks give the components of some named variables in a vector,
from the names and the sizes of the variables alone.

Both are internal:
they live in a protected attribute and in protected modules,
and may change without notice.

This page writes the protected names short;
their full paths are:

| Short name | Full path |
|---|---|
| `_operands` | `gemseo.core.function.array_function.ArrayFunction._operands` |
| `_operation` | `gemseo.core.function._operation` |
| `_OperationFunctionMaker` | `gemseo.core.function._operation._OperationFunctionMaker` |
| `_tree` | `gemseo.core.function._tree` |
| `_get_nodes` | `gemseo.core.function._tree._get_nodes` |
| `_get_leaves` | `gemseo.core.function._tree._get_leaves` |
| `_mask` | `gemseo.core.function._mask` |
| `get_name_to_indices` | `gemseo.core.function._mask.get_name_to_indices` |
| `get_mask` | `gemseo.core.function._mask.get_mask` |
| `unmask` | `gemseo.core.function._mask.unmask` |

## The operands of a function

An [ArrayFunction][gemseo.core.function.array_function.ArrayFunction]
has a protected attribute `_operands`,
which takes one of three forms:

| `_operands` | The function is | Example |
|---|---|---|
| `None` | an unknown node: its structure is not known | the default value |
| `()` | a leaf: it is not built from other functions | a function evaluating a discipline |
| a tuple of functions | a node built from these functions | `(f, g)` for `f + g` |

A number operand is not a function:
`f + 1.0` and `f * 2.0` have the operands `(f,)`.

The default value is `None`,
so a class that sets nothing is an unknown node.
The table below lists what sets `_operands`.

| Function | `_operands` |
|---|---|
| `-f` | `(f,)` |
| `f + g`, `f - g`, `f * g`, `f / g` | `(f, g)` |
| `f + 1.0`, `f * 2.0`, `f.offset(1.0)`, ... | `(f,)` |
| [Concatenate][gemseo.core.function.concatenate.Concatenate] | its functions, in their order |
| [ConsistencyConstraint][gemseo.core.function.consistency_constraint.ConsistencyConstraint] | its coupling function |
| [FunctionFromDiscipline][gemseo.core.function.function_from_discipline.FunctionFromDiscipline] | `()` |
| any other class | `None` |

The operators set `_operands` in `_operation`,
where `_OperationFunctionMaker` builds the result of `+`, `-`, `*` and `/`.

```mermaid
classDiagram
    class ArrayFunction {
        #operands = None
    }
    class Concatenate {
        #operands = functions
    }
    class ConsistencyConstraint {
        #operands = (coupling function,)
    }
    class FunctionFromDiscipline {
        #operands = ()
    }
    class EvaluationFunction
    class TransformedInputFunction
    ArrayFunction <|-- Concatenate
    ArrayFunction <|-- ConsistencyConstraint
    ArrayFunction <|-- FunctionFromDiscipline
    ArrayFunction <|-- BaseProblemFunction
    BaseProblemFunction <|-- EvaluationFunction
    BaseProblemFunction <|-- TransformedInputFunction
```

[EvaluationFunction][gemseo.core.function.evaluation_function.EvaluationFunction]
and [TransformedInputFunction][gemseo.core.function.transformed_input_function.TransformedInputFunction]
wrap a function for a problem;
they stay unknown nodes on purpose,
as they may hold a database in the coordinates of the user.

Replacing the callable of a function once built,
through the setter of `func`,
sets `_operands` to `None`:
the function no longer computes what its operands say.
[set_pt_from_database()][gemseo.core.function.array_function.ArrayFunction.set_pt_from_database]
replaces the callable this way.

## Walking the tree

The module `_tree` walks the tree of a function
through the `_operands` of its nodes.

- `_get_nodes` returns the functions of the tree,
  the function itself included.
  The walk is depth first,
  the operands of a node being walked in their order.
  Each function comes once, compared by identity,
  in the order of its first visit.
- `_get_leaves` returns the nodes whose `_operands` is `()`,
  in the same order.

Both return `None` as soon as they meet an unknown node.

The following tree is the one of `Concatenate((f + (-g), g))`,
where `f` and `g` are leaves.
The numbers give the order of `_get_nodes`;
`_get_leaves` returns `f` then `g`.

```mermaid
graph TD
    c["1: Concatenate"] --> h["2: f + (-g)"]
    c --> g["5: g (leaf)"]
    h --> f["3: f (leaf)"]
    h --> m["4: -g"]
    m --> g
```

`g` is an operand of both the concatenation and `-g`;
the walk visits it once,
after `-g` and before the second operand of the concatenation.
With an operand shared by several functions,
a function can therefore come after one of its operands.

A function can also read the input vector itself,
in addition to evaluating its operands.
A [ConsistencyConstraint][gemseo.core.function.consistency_constraint.ConsistencyConstraint]
reads its target couplings in the vector
and is at the same time a node
whose operand is its coupling function.
A consumer that needs everything the functions read
must look at the nodes of the tree, not only at its leaves.

## Masks of a vector

A vector of a design space concatenates the components of named variables.
The module `_mask` computes masks of such a vector
from the names of its variables, in their order,
and a mapping from these names to the sizes of the variables.

- `get_name_to_indices` gives, for each variable,
  its first and last indices in the vector and its size.
- `get_mask` gives the indices of the components of some variables,
  in the order of their names,
  which can differ from the one of the vector.
  It raises a `ValueError` for a name that is not in the vector.
- `unmask` puts the components of some variables back into a full vector,
  in the order of the vector,
  the components of the other variables being zero.
  It returns a NumPy array for one sample
  and a sparse array for a vector concatenating several samples.

The names can be any iterable, a generator included.

The methods of [BaseFormulation][gemseo.formulation.core.base.BaseFormulation]
call these functions with the sizes of the formulation:

```mermaid
graph LR
    A["get_x_mask_x_swap_order()"] --> M["get_mask"]
    B["mask_x_swap_order()"] --> A
    C["unmask_x_swap_order()"] --> U["unmask"]
    D["_get_dv_indices()"] --> I["get_name_to_indices"]
    M --> I
    U --> I
```

As they depend on names and sizes only,
the functions also apply to a vector that is not the one of the formulation.

!!! note "Known limit"
    With several samples and a mask that leaves out some variables,
    `unmask` returns an array without the columns of these variables;
    see [issue 2143](https://gitlab.com/gemseo/dev/gemseo/-/issues/2143).
