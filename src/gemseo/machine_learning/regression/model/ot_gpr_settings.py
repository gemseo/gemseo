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

from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING
from typing import Final

from openturns import TNC as OT_TNC
from openturns import CovarianceModelImplementation
from openturns import OptimizationAlgorithmImplementation
from pydantic import Field
from pydantic import PositiveInt
from pydantic import field_validator
from pydantic import model_validator

from gemseo.doe.core.base_doe_settings import BaseDOESettings
from gemseo.doe.openturns.settings.ot_opt_lhs import OT_OPT_LHS_Settings
from gemseo.machine_learning.regression.core.base_regressor_settings import (
    BaseRegressorSettings,
)
from gemseo.space.design import DesignSpace

if TYPE_CHECKING:
    from typing import Self


class Trend(StrEnum):
    """The name of a trend."""

    CONSTANT = "constant"
    LINEAR = "linear"
    QUADRATIC = "quadratic"


class CovarianceModel(StrEnum):
    """The name of a covariance model."""

    ABSOLUTE_EXPONENTIAL = "AbsoluteExponential"
    """The absolute exponential kernel."""

    EXPONENTIAL = "Exponential"
    """The exponential kernel."""

    MATERN12 = "Matern12"
    """The Matérn 1/2 kernel."""

    MATERN32 = "Matern32"
    """The Matérn 3/2 kernel."""

    MATERN52 = "Matern52"
    """The Matérn 5/2 kernel."""

    SQUARED_EXPONENTIAL = "SquaredExponential"
    """The squared exponential kernel."""


CovarianceModelType = (
    CovarianceModelImplementation
    | type[CovarianceModelImplementation]
    | CovarianceModel
)

tnc: Final[OT_TNC] = OT_TNC()
"""The TNC algorithm."""


class OTGaussianProcessRegressor_Settings(BaseRegressorSettings):  # noqa: N801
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

    trend: Trend = Field(default=Trend.CONSTANT, description="The name of the trend.")

    optimizer: OptimizationAlgorithmImplementation = Field(
        default=tnc,
        description="The solver used to optimize the covariance model parameters.",
    )

    optimization_space: DesignSpace | None = Field(
        default=None,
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
except a bound of zero width, e.g. for a constant input,
replaced by the bounds of the `ResourceMap` keys
`GaussianProcessFitter-DefaultOptimizationLowerBound`
and `GaussianProcessFitter-DefaultOptimizationUpperBound`.
If `None` or empty,
OpenTURNS defines the bounds of all the parameters.""",
    )

    covariance_model: Sequence[CovarianceModelType] | CovarianceModelType = Field(
        default=CovarianceModel.MATERN52,
        description="""The covariance model of the Gaussian process.

Either an OpenTURNS covariance model class,
an OpenTURNS covariance model class instance,
a name of covariance model,
or a list of OpenTURNS covariance model classes,
OpenTURNS class instances and covariance model names,
whose size is equal to the output dimension.

With categorical input variables,
a name or a class of covariance model defines a single covariance model
over all the numeric input variables,
whatever their order in the input names,
and is combined with a latent variable model per categorical input variable,
while an OpenTURNS covariance model instance is used as is
on the input columns in the order of the input names;
the output dimension must then be 1.""",
    )

    latent_dimension: PositiveInt = Field(
        default=2,
        description="""The dimension of the latent space of each categorical input.

It is capped at the number of labels minus one,
a space of this dimension being enough to hold any configuration of the labels,
with a minimum of one.""",
    )

    multi_start_algo_settings: BaseDOESettings | None = Field(
        default_factory=OT_OPT_LHS_Settings,
        description="""The settings of the DOE algorithm.

This DOE algorithm is used for the multi-start optimization
of the covariance model parameters.

The number of samples corresponds to the number of starting points.
If not set explicitly, its value will be 10.
If `None`, do not use multi-start optimization.
""",
    )

    @field_validator("covariance_model")
    @classmethod
    def __check_covariance_model(
        cls,
        covariance_model: Sequence[CovarianceModelType] | CovarianceModelType,
    ) -> Sequence[CovarianceModelType] | CovarianceModelType:
        """Check that a sequence of covariance models is not empty.

        Args:
            covariance_model: The covariance model.

        Returns:
            The covariance model.

        Raises:
            ValueError: When the covariance model is an empty sequence.
        """
        if (
            isinstance(covariance_model, Sequence)
            and not isinstance(covariance_model, str)
            and not covariance_model
        ):
            msg = (
                "The sequence of covariance models must contain "
                "one covariance model per output component; got an empty sequence."
            )
            raise ValueError(msg)

        return covariance_model

    @model_validator(mode="after")
    def __validate_n_samples(self) -> Self:
        """Validate the number of starting points."""
        if (
            self.multi_start_algo_settings is not None
            and "n_samples" not in self.multi_start_algo_settings.model_fields_set
        ):
            self.multi_start_algo_settings.n_samples = 10

        return self
