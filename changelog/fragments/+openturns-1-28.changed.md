GEMSEO supports `openturns` 1.28 in addition to version 1.27.
With this version,
`OT_SystemFORM` raises a `ValueError` when an elementary event with a non-positive reliability index
is correlated with another elementary event or used twice,
because `ot.SystemFORM` then computes a wrong probability
([openturns#3444](https://github.com/openturns/openturns/issues/3444));
use a sampling algorithm instead.
With this version also,
a sparse `PCERegressor` can keep a different number of terms,
because of the "Orthonormal basis construction and sparse functional chaos improvements"
of [openturns 1.28](https://github.com/openturns/openturns/blob/v1.28/ChangeLog).
