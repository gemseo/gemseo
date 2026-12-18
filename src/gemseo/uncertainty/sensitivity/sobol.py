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
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                           documentation
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Sensitivity analysis based on the Sobol' indices."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import array
from numpy import asarray
from numpy import hstack
from numpy import vstack
from numpy.random import default_rng
from openturns import RankSobolSensitivityAlgorithm
from openturns import Sample
from pandas import Series

from gemseo.doe.factory import doe_library_factory
from gemseo.uncertainty.sensitivity._cv_sobol_indices_estimator import (
    CVSobolIndicesEstimator,
)
from gemseo.uncertainty.sensitivity._seeding import seed_ot_random_generator
from gemseo.uncertainty.sensitivity._sobol_indices_estimator import SobolAnalysisMethod
from gemseo.uncertainty.sensitivity._sobol_indices_estimator import (
    SobolIndicesEstimatorMixin,
)
from gemseo.uncertainty.sensitivity.core.base import BaseSensitivityAnalysis
from gemseo.util.data_conversion import split_array_to_dict_of_arrays
from gemseo.util.seeder import seed
from gemseo.util.string import repr_variable

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping

    from gemseo.core.discipline import Discipline
    from gemseo.dataset.io_dataset import IODataset
    from gemseo.doe.core.base_doe_settings import BaseDOESettings
    from gemseo.formulation.core.base_settings import BaseFormulationSettings
    from gemseo.scenario.backup_settings import BackupSettings
    from gemseo.space.random import RandomSpace
    from gemseo.uncertainty.sensitivity.core.base import FirstOrderIndicesType
    from gemseo.util.typing import MutableStrKeyMapping
    from gemseo.util.typing import RealArray
    from gemseo.util.typing import StrPath


class SobolAnalysis(
    SobolIndicesEstimatorMixin, BaseSensitivityAnalysis[SobolAnalysisMethod]
):
    r"""Sensitivity analysis based on the Sobol' indices.

    Sobol' indices are variance-based sensitivity measures
    that quantify how much each input variable,
    individually or in combination with others,
    contributes to the variance of a model's output.

    Given independent random variables $X_1,\ldots,X_d$,
    the indices are grouped in order:

    - $S_i$ is the first-order Sobol' index
      measuring the individual effect of $X_i$,
    - $S_{i,j}$ is the second-order Sobol' index
      measuring the joint effect between $X_i$ and $X_j$,
    - $S_{i,j,k}$ is the third-order Sobol' index
      measuring the joint effect between $X_i$, $X_j$ and $X_k$,
    - and so on.

    The total Sobol' index $S^T_i$ is defined
    as the sum of the Sobol' indices associated with $X_i$.
    It represents the sum of the individual effect of $X_i$ and
    the joint effects between $X_i$ and any input variable or group of input variables.

    See the [Sobol' analysis][concept-sobol-analysis] concepts
    for the estimators, their confidence intervals and their cost.

    !!! note "There are other Sobol indices for binary events."
        When the variable of interest is a disciplinary output exceeding a threshold,
        it is best to use
        [ROSobolAnalysis][gemseo.uncertainty.sensitivity.ro_sobol.ROSobolAnalysis]
        designed for binary events.
    """

    @dataclass
    class ControlVariate:
        """A control variate based on a cheap discipline.

        If either `indices` or `variance` is missing,
        both are estimated from `n_samples` evaluations of `discipline`.
        """

        discipline: Discipline
        """A cheap discipline, e.g. a surrogate discipline.

        It must have as inputs the input variables and the output variables
        used by `SobolAnalysis`.
        """

        indices: Mapping[SobolAnalysisMethod, FirstOrderIndicesType] = field(
            default_factory=dict
        )
        """The mapping between method names and first-order Sobol' indices.

        If empty, `SobolAnalysis` will compute it.
        """

        n_samples: int = 0
        """The number of samples to estimate the variance and the indices.

        If 0, use 100 times more samples than the number passed at instantiation.
        """

        variance: Mapping[str, RealArray] = field(default_factory=dict)
        """The mapping between output names and output variances.

        If empty, `SobolAnalysis` will compute it.
        """

    default_driver: ClassVar[str] = "OT_SOBOL_INDICES"

    _default_main_method: ClassVar[SobolAnalysisMethod] = SobolAnalysisMethod.FIRST

    __sample_output_variances: dict[str, RealArray]
    """The output variances estimated from the samples.

    The output variances estimated with control variates replace them
    for the outputs whose indices are computed with control variates,
    until the next computation of the indices.
    """

    def __init__(self, samples: IODataset | StrPath = "") -> None:  # noqa: D107
        super().__init__(samples)
        self._output_name_to_estimators = {}
        dataset = self.dataset
        if dataset is None or dataset.empty:
            self._set_output_variances({})
        elif "output_variances" in (misc := dataset.misc):
            # A dataset saved with gemseo 6.3 can store object arrays.
            self._output_variances, self._output_standard_deviations = (
                {name: asarray(value, dtype=float) for name, value in misc[key].items()}
                for key in ("output_variances", "output_standard_deviations")
            )
        else:
            self._set_output_variances(
                split_array_to_dict_of_arrays(
                    dataset
                    .get_view(group_names=dataset.output_group)
                    .to_numpy(dtype=float)
                    .var(0),
                    dataset.variable_name_to_n_components,
                    dataset.output_names,
                )
            )

        self.__sample_output_variances = self._output_variances

    def compute_samples(
        self,
        disciplines: Collection[Discipline],
        random_space: RandomSpace,
        n_samples: int,
        output_names: str | Iterable[str] = (),
        algo_settings: BaseDOESettings | None = None,
        backup_settings: BackupSettings | None = None,
        formulation_settings: BaseFormulationSettings | None = None,
        compute_second_order: bool = True,
    ) -> IODataset:
        r"""
        Args:
            compute_second_order: Whether to compute the second-order indices.

        Raises:
            ValueError: When the DOE algorithm samples a face of the unit hypercube
                mapped to infinite values
                for random variables unbounded below or above
                or when the backup file exists
                and neither `backup_settings.erase`
                nor `backup_settings.load` is `True`.

        Notes:
             All the estimation techniques,
             except the rank-based one,
             expect samples generated using a pick-and-freeze DOE algorithm.
             This is the algorithm used when `algo_settings` is `None` (default).
             This algorithm starts with two independent input datasets
             composed of $N$ independent samples
             and this number $N$ is the usual sampling size for Sobol' analysis.
             When `compute_second_order=False`
             or when the input dimension $d$ is equal to 2,
             $N=\frac{n_\text{samples}}{2+d}$.
             Otherwise, $N=\frac{n_\text{samples}}{2+2d}$.
             The larger $N$,
             the more accurate the estimators of Sobol' indices are.
             Therefore,
             for a small budget `n_samples`,
             the user can choose to set `compute_second_order` to `False`
             to ensure a better estimation of the first- and total-order indices.

        Note:
             The random space is stored in `dataset.misc["random_space"]`,
             unchanged,
             so that the control-variate path can re-sample it.
        """  # noqa: D205, D212, D415
        if algo_settings is None:
            algo_settings = doe_library_factory.create_settings(self.default_driver)

        use_pick_and_freeze, compute_second_order = self._check_doe_settings(
            algo_settings, compute_second_order
        )
        if use_pick_and_freeze:
            algo_settings = algo_settings.model_copy()
            algo_settings.eval_second_order = compute_second_order

        super().compute_samples(
            disciplines,
            random_space,
            n_samples,
            output_names=output_names,
            algo_settings=algo_settings,
            backup_settings=backup_settings,
            formulation_settings=formulation_settings,
        )

        dataset = self.dataset
        dataset: IODataset
        n_inputs = random_space.dimension
        dataset.misc["use_pick_and_freeze"] = use_pick_and_freeze
        output_data = dataset.get_view(group_names=dataset.output_group).to_numpy(
            dtype=float
        )
        if use_pick_and_freeze:
            # If eval_second_order is set to False,
            # the input design is of size N(2+n_X).
            # If eval_second_order is set to True,
            #   if n_X = 2, the input design is of size N(2+n_X).
            #   if n_X != 2, the input design is of size N(2+2n_X).
            # Ref: https://openturns.github.io/openturns/latest/user_manual/_generated/
            # openturns.SobolIndicesExperiment.html#openturns.SobolIndicesExperiment
            sample_size = len(dataset) // (
                2 + n_inputs * (1 + (compute_second_order and n_inputs > 2))
            )
            output_data = output_data[: 2 * sample_size]
        else:
            sample_size = len(dataset)

        dataset.misc["sample_size"] = sample_size
        output_variances = split_array_to_dict_of_arrays(
            output_data.var(0),
            dataset.variable_name_to_n_components,
            dataset.output_names,
        )

        self.dataset.misc["eval_second_order"] = compute_second_order
        self._set_output_variances(output_variances)
        self.__sample_output_variances = self._output_variances
        dataset.misc["random_space"] = random_space
        dataset.misc["n_inputs"] = n_inputs
        dataset.misc["output_variances"] = output_variances
        dataset.misc["output_standard_deviations"] = self._output_standard_deviations
        return dataset

    @staticmethod
    def __read_random_space(
        misc: MutableStrKeyMapping,
    ) -> RandomSpace:
        """Read the random space stored in the miscellaneous data of the dataset.

        Args:
            misc: The miscellaneous data of the dataset.

        Returns:
            The random space used to generate the samples.
        """
        # The random space was stored under "parameter_space" before the
        # renaming of this key; read it so that a misc mapping populated
        # against the previous name still works.
        # A dataset pickled by a previous version is not covered: the
        # ParameterSpace it holds no longer unpickles, see
        # RandomSpace.__setstate__.
        return misc.get("random_space", misc.get("parameter_space"))

    def __execute_cv(
        self,
        sample: Series,
        cv_d: Discipline,
    ) -> Series:
        """Execute a control variate on a sample.

        Args:
            sample: The sample on which the control variate is applied.
            cv_d: The discipline of the control variate.

        Returns:
            The outputs in a pandas series.
        """
        input_sample = sample[self.dataset.input_group]
        io_data = cv_d.execute({
            input_name: input_sample[input_name].to_numpy()
            for input_name in self._input_names
        })
        return Series(
            [io_data[output_name] for output_name in self._output_names],
            index=self._output_names,
        )

    def __compute_cv_stats(self, cv: ControlVariate) -> ControlVariate:
        """Compute the output variances or output indices of the control variate.

        They are computed only if they are not provided.

        Args:
            cv: A control variate.

        Returns:
            The control variate
            with the output variances and output indices computed if needed.
        """
        if cv.variance and cv.indices:
            return cv

        dataset = self.dataset
        n_samples = (
            100 * dataset.misc["sample_size"] * (2 + dataset.misc["n_inputs"])
            if cv.n_samples == 0
            else cv.n_samples
        )
        cv_analysis = self.__class__()
        cv_analysis.compute_samples(
            [cv.discipline],
            random_space=self.__read_random_space(dataset.misc),
            n_samples=n_samples,
            output_names=self._output_names,
            compute_second_order=False,
        )
        cv.variance = cv_analysis.output_variances
        cv.indices = cv_analysis.compute_indices()
        return cv

    def __compute_indices_classically(
        self,
        output_names: Iterable[str],
        algo: SobolAnalysis.Algorithm,
        confidence_level: float,
        use_asymptotic_distributions: bool,
        n_replicates: int,
        seed: int | None = None,
    ) -> SobolAnalysis.SensitivityIndices:
        """Compute the sensitivity indices with OpenTURNS capabilities.

        Args:
            output_names: The output names.
            algo: The algorithm name.
            confidence_level: The confidence level.
            use_asymptotic_distributions: Whether to estimate the confidence intervals
                using the asymptotic distributions.
                Otherwise, use the bootstrap method.
            n_replicates: The number of bootstrap replicates
                used for the computation of the confidence intervals.
            seed: The seed of the OpenTURNS random generator for bootstrapping.
                If `None`,
                the current state of `openturns.RandomGenerator` is used (no reseeding).

        Returns:
            The sensitivity indices.
        """
        self._set_output_variances(self.__sample_output_variances)
        algo_class = self._algo_name_to_class[algo]
        use_rank_algorithm = issubclass(algo_class, RankSobolSensitivityAlgorithm)
        # Bootstrap-based estimation (rank algorithm or non-asymptotic intervals)
        # consumes the random generator, so reseed it for reproducible results.
        do_seed = use_rank_algorithm or not use_asymptotic_distributions

        dataset = self.dataset
        input_data = Sample(
            dataset.get_view(
                group_names=dataset.input_group, variable_names=self._input_names
            ).to_numpy(dtype=float)
        )
        sample_size = dataset.misc.get("sample_size", len(input_data))
        with seed_ot_random_generator(seed if do_seed else None) as seeded:
            for output_name, _, data in self._iter_output_components(output_names):
                estimators = self._output_name_to_estimators.setdefault(output_name, [])
                if data is None:
                    estimators.append(None)
                    continue

                estimator = self._build_estimator(
                    algo_class,
                    input_data,
                    Sample(data),
                    sample_size,
                    n_replicates,
                    use_asymptotic_distributions,
                    confidence_level,
                )
                estimators.append(estimator)
                # Prime bootstrap-based intervals inside the seeded scope so that
                # later get_intervals() calls do not depend on global RNG state.
                if seeded:
                    estimator.algo.getFirstOrderIndicesInterval()
                    if not use_rank_algorithm:
                        estimator.algo.getTotalOrderIndicesInterval()

        if use_rank_algorithm:
            self._indices = self.SensitivityIndices(
                first=self._get_first_order_indices()
            )
        else:
            self._indices = self.SensitivityIndices(
                first=self._get_first_order_indices(),
                second=self._get_second_order_indices(),
                total=self._get_total_order_indices(),
            )

        return self._indices

    def __compute_indices_using_cv(
        self,
        output_names: Iterable[str],
        control_variates: Iterable[ControlVariate],
        confidence_level: float,
        n_replicates: int,
        seed: int | None,
    ) -> SobolAnalysis.SensitivityIndices:
        """Compute the sensitivity indices using control variates.

        Args:
            output_names: The output names.
            control_variates: The control variates.
            confidence_level: The confidence level.
            n_replicates: The number of bootstrap replicates
                used for the computation of the confidence intervals.
            seed: The seed for reproducible results.
                If `None`,
                the current state of `openturns.RandomGenerator` is used
                (no reseeding).

        Returns:
            The sensitivity indices.
        """
        dataset = self.dataset
        n = dataset.misc["sample_size"]

        generator = default_rng(seed)
        bootstrap_samples = []
        for _ in range(n_replicates):
            bootstrap_sample_a = generator.choice(n, n)
            bootstrap_sample_ab = hstack([bootstrap_sample_a, bootstrap_sample_a + n])
            bootstrap_samples.append((bootstrap_sample_a, bootstrap_sample_ab))

        n_inputs = dataset.misc["n_inputs"]
        n_samples_wo_second_order = n * (2 + n_inputs)

        control_variates = [self.__compute_cv_stats(cv) for cv in control_variates]

        cvs_dataset_list = [
            dataset.get_view(indices=range(n_samples_wo_second_order)).apply(
                lambda sample, cv_d=cv.discipline: self.__execute_cv(sample, cv_d),
                axis=1,
            )
            for cv in control_variates
        ]

        output_variances = {
            name: value.copy() for name, value in self.__sample_output_variances.items()
        }
        for output_name in output_names:
            variances = output_variances[output_name]
            output_data = dataset.get_view(
                group_names=dataset.output_group,
                variable_names=output_name,
                indices=range(n_samples_wo_second_order),
            ).to_numpy(dtype=float)
            cvs_output_data = [
                vstack(list(cv_dataset_list[output_name]))
                for cv_dataset_list in cvs_dataset_list
            ]
            estimators = self._output_name_to_estimators[output_name] = []
            for i, sub_output_data in enumerate(output_data.T):
                if sub_output_data.var() == 0.0:
                    estimators.append(None)
                    variances[i] = 0.0
                    continue

                sub_cvs_output_data = [
                    cv_output_data.T[i] for cv_output_data in cvs_output_data
                ]
                sub_cvs_statistics = [
                    (
                        cv.variance[output_name][i],
                        {
                            method: getattr(
                                cv.indices, self._get_index_field_name(method)
                            )[output_name][i]
                            for method in list(SobolAnalysisMethod)
                        },
                    )
                    for cv in control_variates
                ]
                estimator = CVSobolIndicesEstimator(
                    n_inputs,
                    sub_output_data,
                    array(sub_cvs_output_data),
                    sub_cvs_statistics,
                    bootstrap_samples,
                    confidence_level,
                )
                estimators.append(estimator)
                variances[i] = estimator.variance

        self._set_output_variances(output_variances)
        self._indices = self.SensitivityIndices(
            first=self._get_first_order_indices(),
            total=self._get_total_order_indices(),
        )
        return self._indices

    def compute_indices(
        self,
        output_names: str | Iterable[str] = (),
        algo: SobolAnalysis.Algorithm | None = None,
        confidence_level: float = 0.95,
        control_variates: ControlVariate | Iterable[ControlVariate] = (),
        use_asymptotic_distributions: bool = True,
        n_replicates: int = 100,
        seed: int | None = seed,
    ) -> SobolAnalysis.SensitivityIndices:
        """
        Args:
            algo: The name of the algorithm
                to estimate the Sobol' indices from samples.
                All the algorithms assume that the samples have been generated
                using the `OT_SOBOL_INDICES` DOE algorithm,
                except for `Algorithm.RANK`,
                which assumes that they have been generated
                using crude Monte Carlo or quasi-Monte Carlo.
                If `None`,
                use `Algorithm.SALTELLI` or `Algorithm.RANK` according to the samples.
            confidence_level: The confidence level
                of the confidence intervals associated with the estimates.
            control_variates: The control variates based on cheap disciplines, if any.
                The use of control variates is not compatible
                with rank-based estimation (i.e. `algo=Algorithm.RANK`).
            use_asymptotic_distributions: Whether to compute
                the confidence intervals
                of the first- and total-order Sobol' indices
                using the asymptotic distributions;
                otherwise, use the bootstrap method.
                When control variates are used
                or when the algorithm is `Algorithm.RANK` (or `"Rank"`),
                the confidence intervals can only be estimated via bootstrap,
                and so, this argument is ignored.
            n_replicates: The number of bootstrap replicates
                used for the computation of the confidence intervals.
            seed: The seed of the random generator for bootstrapping.
                If `None`,
                the current state of `openturns.RandomGenerator` will be used
                (no reseeding) in the standard case,
                and fresh, unpredictable entropy will be pulled from the OS
                when control variates are used.

        Raises:
            ValueError: If control variates are provided
                and the algorithm is not `Algorithm.SALTELLI`,
                if `Algorithm.RANK` is used with pick-and-freeze (PF) samples
                or if another algorithm is used with non-PF samples.
        """  # noqa:D205,D212,D415
        use_pick_and_freeze = self.dataset.misc.get("use_pick_and_freeze", False)
        algo = self._select_sobol_algorithm(algo, use_pick_and_freeze)
        output_names = self._get_output_names(output_names)
        self._output_name_to_estimators = {}
        if control_variates:
            if algo != self.Algorithm.SALTELLI:
                msg = (
                    "The Saltelli algorithm is required "
                    "for the use of control variates."
                )
                raise ValueError(msg)

            if isinstance(control_variates, self.ControlVariate):
                control_variates = [control_variates]

            return self.__compute_indices_using_cv(
                output_names,
                control_variates,
                confidence_level,
                n_replicates,
                seed,
            )

        return self.__compute_indices_classically(
            output_names,
            algo,
            confidence_level,
            use_asymptotic_distributions,
            n_replicates,
            seed,
        )

    def _get_plot_title(self, output_name: str, output_component: int) -> str:
        """Return the default plot title for an output component.

        Args:
            output_name: The name of the output.
            output_component: The component of the output.

        Returns:
            The default plot title.
        """
        pretty_output_name = repr_variable(
            output_name,
            output_component,
            len(self.indices.first[output_name]),
        )
        return f"Sobol' indices for the output {pretty_output_name}"

    def _get_plot_subtitle(self, output_name: str, output_component: int) -> str:
        """Return the plot subtitle for an output component.

        The subtitle displays the standard deviation (StD) and the variance (Var)
        of the output of interest.

        Args:
            output_name: The name of the output.
            output_component: The component of the output.

        Returns:
            The plot subtitle.
        """
        variance = self.output_variances[output_name][output_component]
        return f"Var={variance:.1e}    StD={variance**0.5:.1e}"
