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
"""Settings of an OpenTURNS Gaussian process."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Final
from typing import TypeAlias

from openturns import TNC as OT_TNC
from openturns import CovarianceModelImplementation
from openturns import OptimizationAlgorithmImplementation
from pydantic import Field
from pydantic import field_validator

from gemseo.doe.core.base_doe_settings import BaseDOESettings
from gemseo.doe.openturns.settings.ot_opt_lhs import OT_OPT_LHS_Settings
from gemseo.space.design import DesignSpace
from gemseo.util.pydantic import BaseSettings


class Trend(StrEnum):
    """The name of a trend."""

    CONSTANT = "constant"
    """The constant trend."""

    LINEAR = "linear"
    """The linear trend."""

    QUADRATIC = "quadratic"
    """The quadratic trend."""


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


CovarianceModelType: TypeAlias = (
    CovarianceModelImplementation
    | type[CovarianceModelImplementation]
    | CovarianceModel
)
"""The type of a covariance model.

Either an OpenTURNS covariance model class,
an OpenTURNS covariance model class instance
or a name of covariance model.
"""

tnc: Final[OT_TNC] = OT_TNC()
"""The TNC algorithm."""


class BaseOTGaussianProcessSettings(BaseSettings):
    """The settings of an OpenTURNS Gaussian process.

    These settings define the trend, the covariance model
    and the optimization of its parameters.
    They are shared by the algorithms using an OpenTURNS Gaussian process,
    e.g.
    [OTGaussianProcessRegressor_Settings][gemseo.machine_learning.regression.model.ot_gpr_settings.OTGaussianProcessRegressor_Settings],
    which adds the settings of a machine learning model,
    the linear algebra method and the latent variables of the categorical inputs.
    To train a Gaussian process regressor,
    use
    [OTGaussianProcessRegressor_Settings][gemseo.machine_learning.regression.model.ot_gpr_settings.OTGaussianProcessRegressor_Settings].
    """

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
With several outputs,
its size can also be the size of the input variable plus the output dimension,
the last components bounding the amplitudes of the outputs.
OpenTURNS defines the bounds of the other parameters,
e.g. the scale parameters of the input variables missing from this space,
from the covariance model and the learning data,
except a bound of zero width,
e.g. for a constant input,
which is replaced by the bounds of the `ResourceMap` keys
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
OpenTURNS class instances and covariance model names.

The size of a list is the output dimension,
the one after the dimension reduction of the outputs if any,
e.g. a PCA.
An OpenTURNS covariance model instance must have an output dimension of 1
and an input dimension equal to the input dimension,
the one after the dimension reduction of the inputs if any.""",
    )

    multi_start_algo_settings: BaseDOESettings | None = Field(
        default_factory=OT_OPT_LHS_Settings,
        validate_default=True,
        description="""The settings of the DOE algorithm.

This DOE algorithm is used for the multi-start optimization
of the covariance model parameters.

If the DOE settings have a number of samples `n_samples`,
it corresponds to the number of starting points
and its value is 10 if not set explicitly,
except when the DOE settings define their `levels`.
If `None`,
do not use multi-start optimization.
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

    @field_validator("multi_start_algo_settings")
    @classmethod
    def __validate_n_samples(
        cls, settings: BaseDOESettings | None
    ) -> BaseDOESettings | None:
        """Set the number of starting points to 10 when it is not set explicitly.

        The default is not set when the user set the `levels` of the DOE settings,
        as the number of samples and the levels are mutually exclusive.

        Args:
            settings: The settings of the DOE algorithm.

        Returns:
            The settings, with a number of starting points of 10
            if they have a number of samples that the user did not set
            and the user did not set their levels.
        """
        if (
            settings is None
            or "n_samples" not in type(settings).model_fields
            or "n_samples" in settings.model_fields_set
            or "levels" in settings.model_fields_set
        ):
            return settings

        # Store a validated copy,
        # so that the object of the caller is not modified,
        # and keep as set only the fields that the user set.
        return settings.model_validate({
            **{name: getattr(settings, name) for name in settings.model_fields_set},
            "n_samples": 10,
        })
