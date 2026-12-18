# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
"""Settings of the Gaussian process regressor from OpenTURNS."""

from __future__ import annotations

from pydantic import Field
from pydantic import PositiveInt

from gemseo.machine_learning.regression.core.base_regressor_settings import (
    BaseRegressorSettings,
)
from gemseo.machine_learning.regression.model.base_ot_gaussian_process_settings import (
    BaseOTGaussianProcessSettings,
)
from gemseo.util.pydantic import update_field


class OTGaussianProcessRegressor_Settings(  # noqa: N801
    BaseOTGaussianProcessSettings, BaseRegressorSettings
):
    """The settings of the Gaussian process regressor from OpenTURNS."""

    use_hmat: bool | None = Field(
        default=None,
        description="""Whether to use HMAT or LAPACK as linear algebra method.

If `None`,
use HMAT when OpenTURNS has HMat support
and the learning size is greater than
[OTGaussianProcessRegressor.max_size_for_lapack][gemseo.machine_learning.regression.model.ot_gpr.OTGaussianProcessRegressor.max_size_for_lapack],
and LAPACK otherwise.

`True` requires HMat support,
which the PyPI and conda-forge builds of OpenTURNS lack.""",
    )

    latent_dimension: PositiveInt = Field(
        default=2,
        description="""The dimension of the latent space of each categorical input.

It is capped at the number of labels minus one,
a space of this dimension being enough to hold any configuration of the labels,
with a minimum of one.""",
    )


update_field(
    OTGaussianProcessRegressor_Settings,
    "optimization_space",
    description="""The space of the covariance model parameters to optimize.

A variable of this space is named after an input variable
and its components bound the scale parameters of this input variable.
For an input variable transformed by a dimension reduction,
e.g. a PCA,
the size of the input variable is its size after this reduction.
With several outputs,
its size can also be the size of the input variable plus the output dimension,
the last components bounding the amplitudes of the outputs;
for outputs transformed by a dimension reduction,
e.g. a PCA, even one keeping the dimension,
these amplitudes are the ones of the transformed outputs,
e.g. the principal components,
and the output dimension is the one after this reduction.
This space cannot be used
when the transformer of the group of input variables reduces the dimension.
OpenTURNS defines the bounds of the other parameters,
e.g. the scale parameters of the input variables missing from this space
or the latent variables,
from the covariance model and the learning data,
except a bound of zero width,
e.g. for a constant input,
which is replaced by the bounds of the `ResourceMap` keys
`GaussianProcessFitter-DefaultOptimizationLowerBound`
and `GaussianProcessFitter-DefaultOptimizationUpperBound`.
If `None` or empty,
OpenTURNS defines the bounds of all the parameters.""",
)
update_field(
    OTGaussianProcessRegressor_Settings,
    "covariance_model",
    description="""The covariance model of the Gaussian process.

Either an OpenTURNS covariance model class,
an OpenTURNS covariance model class instance,
a name of covariance model,
or a list of OpenTURNS covariance model classes,
OpenTURNS class instances and covariance model names.

The size of a list is the output dimension,
the one after the dimension reduction of the outputs if any,
e.g. a PCA.
An OpenTURNS covariance model instance must have an output dimension of 1
and an input dimension equal to the input dimension,
the one after the dimension reduction of the inputs if any.

With categorical input variables,
a name or a class of covariance model defines a single covariance model
over all the numeric input variables,
whatever their order in the input names,
and is combined with a latent variable model per categorical input variable,
while an OpenTURNS covariance model instance is used as is
on the input columns in the order of the input names;
the output dimension must then be 1.""",
)
