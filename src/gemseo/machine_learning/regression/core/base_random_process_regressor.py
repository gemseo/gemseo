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
"""A base class for regressors based on a random process.

A class implementing a Gaussian process regressor must derive from it.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from numpy import atleast_2d

from gemseo.machine_learning.data_formatter.regression_data_formatters import (
    RegressionDataFormatters,
)
from gemseo.machine_learning.regression.core.base_regressor import BaseRegressor
from gemseo.util.seeder import Seeder

if TYPE_CHECKING:
    from gemseo.machine_learning.core.model.base_ml_model import DataType
    from gemseo.machine_learning.core.model.base_ml_model import InputDataType
    from gemseo.util.typing import RealArray


class BaseRandomProcessRegressor(BaseRegressor):
    """A base class for regressors based on a random process."""

    _seeder: Seeder
    """A seed generator."""

    def _post_init(self):
        super()._post_init()
        self._seeder = Seeder()

    def _transform_data(self, data: RealArray, name: str, inverse: bool) -> RealArray:
        """Transform a data array, possibly with leading axes.

        Args:
            data: The original data array,
                shaped as $(..., p)$,
                i.e. with any number of leading axes,
                including none.
            name: The name of the variable or group to transform.
            inverse: Whether to use the inverse transformation.

        Returns:
            The transformed data,
            shaped as $(..., q)$.
        """
        # super()._transform_data expects a 2D array
        # whose last axis is the dimension of the variable.
        if data.ndim == 2:
            return super()._transform_data(data, name, inverse)

        shape = data.shape
        transformed_data = super()._transform_data(
            data.reshape(-1, shape[-1]), name, inverse
        )
        return transformed_data.reshape(*shape[:-1], transformed_data.shape[-1])

    @RegressionDataFormatters.format_input()
    def predict_std(
        self,
        input_data: InputDataType,
    ) -> RealArray:
        """Predict the standard deviation from input data.

        The user can specify these input data either as a NumPy array,
        e.g. `array([1., 2., 3.])`
        or as a dictionary of NumPy arrays,
        e.g.  `{'a': array([1.]), 'b': array([2., 3.])}`.

        If the NumPy arrays are of dimension 2,
        their i-th rows represent the input data of the i-th sample;
        while if the NumPy arrays are of dimension 1,
        there is a single sample.

        Args:
            input_data: The input data.

        Returns:
            The standard deviation at the query points,
            shaped as $(N, p)$ with $N$ the number of samples
            and $p$ the dimension of the transformed output space,
            or as $(p,)$ when the input data is a single sample
            passed as 1D data.

        Warning:
           This statistic is expressed in relation to the transformed output space.
           If the original output space is different from the transformed one,
           you can estimate this statistic in relation to the original output space
           from the samples returned by the
           [compute_samples()][gemseo.machine_learning.regression.core.base_random_process_regressor.BaseRandomProcessRegressor.compute_samples]
           method.
        """
        return self._predict_std(input_data)

    @abstractmethod
    def _predict_std(self, input_data: RealArray) -> RealArray:
        """Predict the standard deviation from transformed input data.

        Args:
            input_data: The $N$ transformed input points of dimension $d$
                at which to observe the conditioned Gaussian process;
                shaped as $(N, d)$.

        Returns:
            The standard deviation at the input points
            in the transformed output space;
            shaped as $(N, p)$
            with $p$ the dimension of the transformed output space.
        """

    @abstractmethod
    def compute_samples(
        self, input_data: InputDataType, n_samples: int, seed: int | None = None
    ) -> DataType:
        """Sample a random vector from the conditioned Gaussian process.

        The user can specify the input data either as a NumPy array,
        e.g. `array([1., 2., 3.])`
        or as a dictionary of NumPy arrays,
        e.g.  `{'a': array([1.]), 'b': array([2., 3.])}`.

        If the NumPy arrays are of dimension 2,
        their i-th rows represent the input data of the i-th point;
        while if the NumPy arrays are of dimension 1,
        there is a single point.

        Args:
            input_data: The $N$ input points of dimension $d$
                at which to observe the conditioned Gaussian process.
            n_samples: The number of samples $M$.
            seed: The seed for reproducible results.

        Returns:
            The output samples in the original output space,
            shaped as $(M, N, p)$ where $p$ is the output dimension,
            or as $(M, p)$ when the input data is a single point
            passed as 1D data.
            When the input data is a dictionary,
            the output samples are a dictionary of NumPy arrays
            indexed by the output names,
            with the same shapes where $p$ is the dimension of the output.
        """

    def predict_covariance(
        self,
        input_data: InputDataType,
    ) -> RealArray:
        r"""Predict the covariance matrix from input data.

        Args:
            input_data: The $N$ input points of dimension $d$
                at which to observe the conditioned Gaussian process;
                shaped as $(N, d)$,
                or as $(d,)$ for a single point,
                or as a dictionary of NumPy arrays
                indexed by the input names.
                The categorical input variables, if any,
                can be given by their labels or by their positions.

        Returns:
            The posterior covariance matrix at the input points,
            as a NumPy array even when the input data is a dictionary,
            of shape $(Np, Np)$
            with $p$ the dimension of the transformed output space.
            The covariance between
            the $k$-th output
            at the $i$-th input point
            and the $l$-th output
            at the $j$-th input point
            is located at
            the $m$-th line and $n$-th column
            with $m=ip+k$, $n=jp+l$,
            $i,j\in\{0,\ldots,N-1\}$
            and $k,l\in\{0,\ldots,p-1\}$.

        Warning:
           This statistic is expressed in relation to the transformed output space.
           If the original output space is different from the transformed one,
           you can estimate this statistic in relation to the original output space
           from the samples returned by the
           [compute_samples()][gemseo.machine_learning.regression.core.base_random_process_regressor.BaseRandomProcessRegressor.compute_samples]
           method.
        """
        return self.__predict_covariance(
            atleast_2d(self._convert_input_data_to_array(input_data))
        )

    @RegressionDataFormatters.format_transform(transform_outputs=False)
    def __predict_covariance(self, input_data: RealArray) -> RealArray:
        """Predict the covariance matrix from input data with positions.

        Args:
            input_data: The input data,
                with the positions of the labels of the categorical input variables.

        Returns:
            The posterior covariance matrix at the input points.
        """
        return self._predict_covariance(input_data)

    @abstractmethod
    def _predict_covariance(self, input_data: RealArray) -> RealArray:
        """Predict the covariance matrix from transformed input data.

        Args:
            input_data: The $N$ transformed input points of dimension $d$
                at which to observe the conditioned Gaussian process;
                shaped as $(N, d)$.

        Returns:
            The posterior covariance matrix at the input points
            in the transformed output space;
            shaped as $(Np, Np)$
            with $p$ the dimension of the transformed output space;
            the covariance between
            the $k$-th output at the $i$-th input point
            and the $l$-th output at the $j$-th input point
            is located at the $(ip+k)$-th line and $(jp+l)$-th column.
        """
