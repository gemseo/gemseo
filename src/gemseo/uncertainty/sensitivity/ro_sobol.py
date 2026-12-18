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
"""Reliability-oriented Sobol' analysis."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import NoReturn

from numpy import array
from numpy import cumsum
from numpy import exp
from numpy import flatnonzero
from numpy import isfinite
from numpy import isnan
from numpy import newaxis
from numpy import split
from numpy import unique
from numpy import vstack
from numpy import zeros
from scipy.stats import norm

from gemseo.dataset.io_dataset import IODataset
from gemseo.doe.custom_doe.settings.custom_doe_settings import CustomDOE_Settings
from gemseo.doe.factory import doe_library_factory
from gemseo.scenario.evaluation import EvaluationScenario
from gemseo.space.design import DesignSpace
from gemseo.uncertainty.reliability.scenario import ReliabilityScenario
from gemseo.uncertainty.sensitivity._is_sobol_indices_estimator import (
    ISSobolIndicesEstimator,
)
from gemseo.uncertainty.sensitivity._seeding import seed_ot_random_generator
from gemseo.uncertainty.sensitivity._sobol_indices_estimator import SobolAnalysisMethod
from gemseo.uncertainty.sensitivity._sobol_indices_estimator import (
    SobolIndicesEstimatorMixin,
)
from gemseo.uncertainty.sensitivity.base_ro import BaseROSensitivityAnalysis
from gemseo.uncertainty.sensitivity.is_form_sampler_settings import (
    ISFORMSampler_Settings,
)
from gemseo.util.pydantic import log_replaced_setting
from gemseo.util.seeder import seed as default_seed

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from gemseo.core.discipline import Discipline
    from gemseo.formulation.core.base_settings import BaseFormulationSettings
    from gemseo.scenario.backup_settings import BackupSettings
    from gemseo.space.random import RandomSpace
    from gemseo.uncertainty.reliability.event import Event
    from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings
    from gemseo.util.typing import RealArray
    from gemseo.util.typing import StrPath


logger = logging.getLogger(__name__)


class ROSobolAnalysis(
    SobolIndicesEstimatorMixin, BaseROSensitivityAnalysis[SobolAnalysisMethod]
):
    r"""Reliability-oriented Sobol' analysis.

    This reliability-oriented sensitivity analysis estimates
    the Sobol' indices of a binary event,
    e.g. a disciplinary output exceeding a threshold.

    !!! warning "These Sobol' indices are not for raw disciplinary outputs."
        For the Sobol' indices of a disciplinary output,
        it is best to use
        [SobolAnalysis][gemseo.uncertainty.sensitivity.sobol.SobolAnalysis].

    A crude Monte Carlo estimation of these indices is intractable for rare events.
    Instead, this analysis currently combines three ingredients:

    - the first-order reliability method (FORM)
      to locate the most probable failure point (MPFP), a.k.a. design point,
    - an importance sampling (IS) auxiliary density,
      namely a unit-variance normal distribution
      centered on the design point in the standard space,
      so that the samples land around the limit state,
    - IS estimators of the Sobol' indices of the binary event
      using this IS auxiliary density.

    As the auxiliary density depends on the design point of an event,
    each event is processed independently
    and the Sobol' indices are estimated event by event.

    See the [rare events][concept-rosobol-analysis] part
    of the sensitivity analysis concepts
    for the estimators, their confidence intervals and their cost.

    !!! note "The Sobol' indices are computed in the standard space"
        The pick-and-freeze design is drawn from the IS auxiliary density
        in the standard space,
        so the indices quantify the influence of the *standard* uncertain inputs.
        For independent marginals,
        these standard inputs map one-to-one to the physical inputs
        and share their names.
    """

    __n_listed_failed_samples: ClassVar[int] = 10
    """The maximum number of failed samples listed in the error message."""

    def __init__(self, samples: IODataset | StrPath = "") -> None:  # noqa: D107
        super().__init__(samples)
        self._output_name_to_estimators = {}
        dataset = self.dataset
        # The variance of the indicator of an event of probability p is p(1-p).
        event_to_probability = (
            {}
            if dataset is None or dataset.empty
            else dataset.misc.get("probability", {})
        )
        self._set_output_variances({
            event_name: array([probability * (1.0 - probability)])
            for event_name, probability in event_to_probability.items()
        })

    def compute_samples(  # noqa: D102
        self,
        disciplines: Sequence[Discipline],
        random_space: RandomSpace,
        events: Mapping[str, Event],
        n_samples: int,
        algo_settings: ISFORMSampler_Settings | None = None,
        backup_settings: BackupSettings | None = None,
        formulation_settings: BaseFormulationSettings | None = None,
        compute_second_order: bool = True,
    ) -> IODataset:
        r"""
        Args:
            events: The events of interest,
                indexed by their names,
                e.g. `{"y_high": y > 3.0}` with `y = analysis.get_event_variables("y")`.
                Each event is processed independently,
                with its own FORM design point, auxiliary density and sampling design.
                Reminder: FORM and SORM do not support event combinations,
                e.g. `{"y_high_z_low": (y > 3.0) & (z < 5.6)}`.
            n_samples: The maximum total number of model evaluations
                spent over all the events,
                including the evaluations performed by FORM
                to locate the design point of every event.
                Once every design point has been located,
                the budget left is split equally between the events
                to draw their Sobol' samples.
            algo_settings: The settings of the sampling algorithm
                (see
                [ISFORMSampler_Settings][gemseo.uncertainty.sensitivity.is_form_sampler_settings.ISFORMSampler_Settings]).
                The DOE algorithm of `algo_settings.doe_settings`
                is either the pick-and-freeze strategy
                ([OT_SOBOL_INDICES_Settings][gemseo.doe.openturns.settings.ot_sobol_indices.OT_SOBOL_INDICES_Settings],
                default)
                or a Monte Carlo, quasi-Monte Carlo
                or Latin hypercube sampling algorithm,
                e.g. `OT_MONTE_CARLO_Settings`, `OT_SOBOL_Settings`
                or `OT_LHS_Settings`.
                The `n_samples` setting of `algo_settings.doe_settings`
                is replaced by the per-event sampling budget.
                If the `seed` setting of `algo_settings.doe_settings` is `None`,
                use the default seed of gemseo
                ([seed][gemseo.util.seeder.seed]),
                so that repeated calls with the same arguments
                draw the same samples.
                If `None`, use the default settings.
            backup_settings: The settings of the backup file
                to store the model evaluations of the sampling phase if any;
                the evaluations of FORM are not backed up.
            formulation_settings: The settings of the MDO formulation.
                If `None`, use the default settings of the MDF formulation.
            compute_second_order: Whether to compute the second-order indices.
                Only available with a pick-and-freeze design.

        Raises:
            TypeError: When `algo_settings` is neither `None`
                nor an `ISFORMSampler_Settings`.
            ValueError: When `events` is empty
                or when `n_samples` is too small
                to draw a sample for each event after the FORM evaluations
                or when the settings of the DOE algorithm
                have no `n_samples` setting
                or when the DOE algorithm samples the boundary of the unit hypercube
                or when a model evaluation of the sampling phase
                raises a `ValueError`
                or returns a non-finite output of an event
                or when an output of an event has more than one component
                or when the backup file exists
                and neither `backup_settings.erase`
                nor `backup_settings.load` is `True`.
                Only the model evaluations raising a `ValueError`
                are collected into this error;
                any other exception raised by the model propagates as it is.

        Notes:
             All the estimation techniques,
             except the rank-based one,
             expect samples generated using a pick-and-freeze DOE algorithm.
             This is the algorithm used
             when `algo_settings.doe_settings` is `None` (default).
             After the FORM stage,
             this algorithm starts with two independent input datasets
             composed of $N$ independent samples
             and this number $N$ is the usual sampling size for Sobol' analysis.
             When `compute_second_order=False`
             or when the input dimension $d$ is equal to 2,
             $N=\frac{b}{2+d}$
             with $b=(n_\text{samples}-n_\text{FORM})/n_\text{events}$
             where $n_\text{samples}$ is the total budget,
             $n_\text{FORM}$ is the total number of FORM evaluations,
             and $n_\text{events}$ is the number of events.
             Otherwise, $N=\frac{b}{2+2d}$.
             The larger $N$,
             the more accurate the estimators of Sobol' indices are.
             Therefore,
             for a small budget `n_samples`,
             the user can choose to set `compute_second_order` to `False`
             to ensure a better estimation of the first- and total-order indices.
        """  # noqa: D205, D212, D415
        if not events:
            msg = (
                "The mapping 'events' is empty; "
                "ROSobolAnalysis requires at least one event."
            )
            raise ValueError(msg)

        if algo_settings is not None and not isinstance(
            algo_settings, ISFORMSampler_Settings
        ):
            msg = (
                "algo_settings must be an ISFORMSampler_Settings; "
                f"got {type(algo_settings).__name__}; "
                "pass the DOE settings as "
                "ISFORMSampler_Settings(doe_settings=...) "
                "and the FORM settings as "
                "ISFORMSampler_Settings(form_settings=...)."
            )
            raise TypeError(msg)

        # Check the backup settings before FORM evaluates the model,
        # so that a bad backup configuration does not waste these evaluations.
        if backup_settings is not None:
            backup_settings._check_existing_file()
        algo_settings = algo_settings or ISFORMSampler_Settings()
        form_settings = algo_settings.form_settings
        doe_settings = (
            algo_settings.doe_settings
            or doe_library_factory.create_settings("OT_SOBOL_INDICES")
        )

        if "n_samples" not in type(doe_settings).model_fields:
            msg = (
                f"The DOE algorithm {doe_settings.target_class_name!r} "
                "has no 'n_samples' setting "
                "to receive the sampling budget of each event."
            )
            raise ValueError(msg)

        use_pick_and_freeze, compute_second_order = self._check_doe_settings(
            doe_settings, compute_second_order
        )
        algo_name = doe_settings.target_class_name
        doe_library = doe_library_factory.create(algo_name)

        dimension = random_space.dimension

        event_names = list(events)
        n_events = len(events)
        event_to_standard_samples = []
        event_to_indicator = []
        event_to_sample_size = {}
        event_to_probability = {}
        event_to_design_point = {}

        # First pass: locate the design point of every event with FORM.
        # The FORM evaluations are part of the shared n_samples budget,
        # so they must all be known before allocating the sampling budget.
        n_form_evaluations_total = 0
        for event_name, event in events.items():
            standard_design_point, n_form_evaluations = (
                self.__compute_standard_design_point(
                    disciplines,
                    random_space,
                    event_name,
                    event,
                    form_settings,
                    formulation_settings,
                )
            )
            event_to_design_point[event_name] = standard_design_point
            n_form_evaluations_total += n_form_evaluations

        # n_samples is the total budget of model evaluations over all the events,
        # FORM included; the rest is split equally between the events
        # and spent on their Sobol' sampling.
        sampling_budget = n_samples - n_form_evaluations_total
        sampling_factor = 2 + dimension * (1 + (compute_second_order and dimension > 2))
        # Only the pick-and-freeze design needs N(2+d) (or N(2+2d)) rows per event;
        # the Rank/i.i.d. design only needs at least one sample per event.
        min_sampling_budget = (
            n_events * sampling_factor if use_pick_and_freeze else n_events
        )
        if sampling_budget < min_sampling_budget:
            msg = (
                f"n_samples ({n_samples}) is too small to draw a sample "
                f"for each of the {n_events} event(s) "
                f"after their {n_form_evaluations_total} FORM evaluations; "
                "increase n_samples."
            )
            raise ValueError(msg)

        budget = sampling_budget // n_events

        log_replaced_setting(
            doe_settings, "n_samples", budget, "the per-event sampling budget"
        )

        update = {"n_samples": budget}
        if use_pick_and_freeze:
            update["eval_second_order"] = compute_second_order

        # The DOE algorithm and the OpenTURNS random generator share one seed:
        # the integer seed setting if any, otherwise the default seed of gemseo.
        # A NumPy random generator as seed setting is left to the DOE algorithm.
        # A plugin DOE algorithm may have no seed setting.
        settings_seed = getattr(doe_settings, "seed", None)
        if isinstance(settings_seed, int):
            seed = settings_seed
        else:
            seed = default_seed
            if settings_seed is None and "seed" in type(doe_settings).model_fields:
                update["seed"] = seed

        settings = doe_settings.model_copy()
        for name, value in update.items():
            setattr(settings, name, value)

        # The DOE algorithm samples the unit hypercube;
        # the standard normal quantiles of these unit samples,
        # shifted by the design point of an event,
        # are distributed according to the auxiliary density of this event
        # (the auxiliary marginals are independent unit-variance normals).
        # As the budget and the seed are the same for all the events,
        # so are the unit samples.
        with seed_ot_random_generator(seed):
            unit_samples = doe_library.sample_unit_hypercube(dimension, settings)

        # The standard normal quantiles of the unit samples are computed here,
        # not by RandomSpace.untransform_vect,
        # and are infinite at 0 and 1 for every component,
        # as the standard normal distribution is unbounded;
        # so the open unit hypercube is required whatever the random variables.
        if ((unit_samples <= 0.0) | (unit_samples >= 1.0)).any():
            msg = (
                f"The DOE algorithm {algo_name!r} "
                "has sampled the boundary of the unit hypercube, "
                "whose standard normal quantiles are infinite; "
                "use a randomized design, e.g. scrambled."
            )
            raise ValueError(msg)

        standard_quantiles = norm.ppf(unit_samples)
        if use_pick_and_freeze:
            # The pick-and-freeze design is the largest one
            # whose number of rows N(2+d) (or N(2+2d)) does not exceed the budget.
            sample_size = budget // sampling_factor
        else:
            sample_size = len(unit_samples)

        # The map from the standard space to the physical space.
        ot_distribution = random_space.variables.distribution.distribution
        inverse_transform = ot_distribution.getInverseIsoProbabilisticTransformation()

        # Shift the shared samples to the design point of every event.
        event_to_samples = {
            event_name: standard_quantiles + event_to_design_point[event_name]
            for event_name in events
        }
        event_to_output_values = self.__evaluate_model(
            disciplines,
            random_space,
            events,
            {
                event_name: array(inverse_transform(standard_samples))
                for event_name, standard_samples in event_to_samples.items()
            },
            formulation_settings,
            backup_settings,
        )

        for event_name, event in events.items():
            standard_design_point = event_to_design_point[event_name]
            standard_samples = event_to_samples[event_name]
            # The event probability is the IS estimate mean(w * 1_F),
            # where w = phi(u) / phi(u - u*) is the likelihood ratio
            # between the true standard normal density and the auxiliary density
            # and 1_F is the event indicator; log w = -u* . u + |u*|^2 / 2.
            indicator = event.evaluate(event_to_output_values[event_name]).astype(float)
            weights = exp(
                -standard_samples @ standard_design_point
                + standard_design_point @ standard_design_point / 2
            )

            event_to_standard_samples.append(standard_samples)
            event_to_indicator.append(indicator[:, newaxis])
            event_to_sample_size[event_name] = sample_size
            event_to_probability[event_name] = float((weights * indicator).mean())

        variables = random_space.variables
        variable_names = list(variables)
        dataset = self.__create_dataset(
            event_names,
            event_to_standard_samples,
            event_to_indicator,
            variable_names,
            {name: variable.size for name, variable in variables.items()},
        )
        dataset.misc["use_pick_and_freeze"] = use_pick_and_freeze
        dataset.misc["eval_second_order"] = compute_second_order
        dataset.misc["sample_size"] = event_to_sample_size
        dataset.misc["probability"] = event_to_probability
        dataset.misc["design_point"] = event_to_design_point
        self.dataset = dataset
        self._input_names = variable_names
        self._output_names = event_names
        return dataset

    @staticmethod
    def __compute_standard_design_point(
        disciplines: Sequence[Discipline],
        random_space: RandomSpace,
        event_name: str,
        event: Event,
        form_settings: OT_FORM_Settings,
        formulation_settings: BaseFormulationSettings | None,
    ) -> tuple[RealArray, int]:
        """Locate the design point of an event in the standard space using FORM.

        Args:
            disciplines: The disciplines that make up the model.
            random_space: The random space.
            event_name: The name of the event.
            event: The event of interest.
            form_settings: The settings of the FORM algorithm.
            formulation_settings: The settings of the MDO formulation.

        Returns:
            The design point in the standard space
            and the number of model evaluations performed by FORM.
        """
        scenario = ReliabilityScenario(
            disciplines, random_space, formulation_settings=formulation_settings
        )
        scenario.add_event(event, event_name)
        scenario.execute(form_settings)
        result = scenario.event_name_to_reliability_result[event_name]
        n_evaluations = result.raw_result.getOptimizationResult().getCallsNumber()
        return result.design_point.standard, n_evaluations

    def __evaluate_model(
        self,
        disciplines: Sequence[Discipline],
        random_space: RandomSpace,
        events: Mapping[str, Event],
        event_to_physical_samples: Mapping[str, RealArray],
        formulation_settings: BaseFormulationSettings | None,
        backup_settings: BackupSettings | None,
    ) -> dict[str, dict[str, RealArray]]:
        """Evaluate the disciplinary outputs of the events at given physical samples.

        All the events are evaluated by a single scenario
        to back up their evaluations in a single file:
        appending the evaluations of several scenarios to the same file
        corrupts it, as the file is written by iteration index.
        The samples of all the events are stacked and deduplicated,
        as the database of a scenario stores one entry per input value:
        two events with the same design point have the same samples
        and a pick-and-freeze design with a single input repeats samples.

        Args:
            disciplines: The disciplines that make up the model.
            random_space: The random space.
            events: The events of interest, indexed by their names.
            event_to_physical_samples: The samples in the physical space
                of each event, each shaped as `(n_samples, input_dimension)`.
            formulation_settings: The settings of the MDO formulation.
            backup_settings: The settings of the backup file
                to store the model evaluations if any.

        Returns:
            For each event, the disciplinary output samples indexed by output name.
        """
        event_to_output_names = {
            event_name: {
                elementary_event.name
                for intersection_event in event
                for elementary_event in intersection_event
            }
            for event_name, event in events.items()
        }
        output_names = sorted(set().union(*event_to_output_names.values()))
        stacked_samples = vstack(list(event_to_physical_samples.values()))
        unique_samples, inverse = unique(stacked_samples, axis=0, return_inverse=True)
        # Depending on the version of NumPy, the inverse indices may be 2D.
        inverse = inverse.ravel()

        # The custom DOE algorithm maps the samples to the unit hypercube
        # and back with the transformation of the input space.
        # For a random space, this transformation is iso-probabilistic,
        # so that a sample deep in a tail is moved by the round-off errors
        # of its cumulative distribution function
        # or even mapped to an infinite value.
        # For an unbounded design space, this transformation is the identity,
        # so that the model is evaluated exactly at the samples.
        input_space = DesignSpace()
        for name, variable in random_space.variables.items():
            input_space.add_variable(name, size=variable.size)

        scenario = EvaluationScenario(
            disciplines,
            input_space,
            name="ROSobolAnalysisSamplingPhase",
            formulation_settings=formulation_settings,
        )
        for output_name in output_names:
            scenario.add_observable(output_name)

        self._set_backup_settings(scenario, backup_settings)
        # The DOE algorithm calls the callbacks after each successful evaluation only,
        # with the index of the sample.
        evaluated_indices = set()
        scenario.execute(
            CustomDOE_Settings(
                samples=unique_samples,
                callbacks=[lambda index, _: evaluated_indices.add(index)],
            )
        )
        failed_indices = [
            index
            for index in range(len(unique_samples))
            if index not in evaluated_indices
        ]
        if failed_indices:
            self.__raise_failed_evaluations(
                failed_indices, unique_samples, "failed", random_space
            )

        dataset = scenario.to_dataset()

        output_name_to_unique_values = {}
        for output_name in output_names:
            values = dataset.get_view(
                group_names=dataset.output_group, variable_names=output_name
            ).to_numpy(dtype=float)
            if values.shape[1] > 1:
                msg = (
                    f"The event output {output_name!r} has {values.shape[1]} "
                    "components; ROSobolAnalysis only supports event outputs "
                    "with a single component."
                )
                raise ValueError(msg)

            output_name_to_unique_values[output_name] = values[:, 0]

        sizes = [len(samples) for samples in event_to_physical_samples.values()]
        event_to_rows = dict(
            zip(events, split(inverse, cumsum(sizes)[:-1]), strict=True)
        )
        event_to_outputs = {
            event_name: {
                output_name: output_name_to_unique_values[output_name][rows]
                for output_name in event_to_output_names[event_name]
            }
            for event_name, rows in event_to_rows.items()
        }

        # The DOE algorithm does not stop at a NaN output
        # and a comparison with NaN is False,
        # so a non-finite output would silently count as an event not occurring.
        # As the scenario observes the outputs of all the events at every sample,
        # only the outputs of an event at the samples of this event are checked.
        non_finite_indices = set()
        non_finite_output_names = set()
        for event_name, outputs in event_to_outputs.items():
            is_finite = isfinite(vstack(list(outputs.values())))
            non_finite_indices.update(
                event_to_rows[event_name][flatnonzero(~is_finite.all(axis=0))].tolist()
            )
            non_finite_output_names.update(
                name
                for name, output_is_finite in zip(outputs, is_finite, strict=True)
                if not output_is_finite.all()
            )

        if non_finite_indices:
            output_names = ", ".join(
                repr(name) for name in sorted(non_finite_output_names)
            )
            self.__raise_failed_evaluations(
                sorted(non_finite_indices),
                unique_samples,
                f"returned a non-finite value of the event output(s) {output_names}",
                random_space,
            )

        return event_to_outputs

    @classmethod
    def __raise_failed_evaluations(
        cls,
        failed_indices: Sequence[int],
        samples: RealArray,
        failure: str,
        random_space: RandomSpace,
    ) -> NoReturn:
        """Raise an error for model evaluations of the sampling phase that failed.

        Args:
            failed_indices: The indices of the samples whose evaluation failed.
            samples: The input samples evaluated by the sampling phase.
            failure: The failure of these evaluations,
                completing "N of the M model evaluations of the sampling phase".
            random_space: The random space,
                whose variable names and sizes label the values of a failed sample.

        Raises:
            ValueError: Always.
        """
        sizes = [variable.size for variable in random_space.variables.values()]
        stops = cumsum(sizes)
        failed_samples = []
        for index in failed_indices[: cls.__n_listed_failed_samples]:
            items = []
            for name, start, stop in zip(
                random_space.variables, stops - sizes, stops, strict=True
            ):
                values = [f"{value:.6g}" for value in samples[index, start:stop]]
                items.append(
                    f"{name}: {values[0]}"
                    if len(values) == 1
                    else f"{name}: [{', '.join(values)}]"
                )

            failed_samples.append("{" + ", ".join(items) + "}")

        failed_samples = ", ".join(failed_samples)
        if len(failed_indices) > cls.__n_listed_failed_samples:
            failed_samples += ", ..."

        msg = (
            f"{len(failed_indices)} of the "
            f"{len(samples)} model evaluations of the sampling phase "
            f"{failure}, at the input values {failed_samples}; "
            "ROSobolAnalysis requires every model evaluation to succeed."
        )
        raise ValueError(msg)

    @staticmethod
    def __create_dataset(
        event_names: list[str],
        standard_samples_per_event: list[RealArray],
        indicator_per_event: list[RealArray],
        variable_names: list[str],
        variable_sizes: Mapping[str, int],
    ) -> IODataset:
        """Create the dataset of the standard samples and indicators of all the events.

        As each event has its own design,
        the per-event input samples are stacked vertically into a single input group
        and each event has its own output column,
        non-zero only on the rows of its design.
        The row range of each event is stored in `dataset.misc["event_slices"]`.

        Args:
            event_names: The names of the events.
            standard_samples_per_event: The input samples in the standard space
                of each event, each shaped as `(n_samples_e, input_dimension)`.
            indicator_per_event: The indicator of each event,
                each shaped as `(n_samples_e, 1)`.
            variable_names: The names of the random variables.
            variable_sizes: The sizes of the random variables.

        Returns:
            The dataset of the standard samples and indicators.
        """
        input_data = vstack(standard_samples_per_event)
        n_rows = len(input_data)
        output_data = zeros((n_rows, len(event_names)))
        event_slices = {}
        start = 0
        for column, (event_name, indicator) in enumerate(
            zip(event_names, indicator_per_event, strict=True)
        ):
            stop = start + len(indicator)
            output_data[start:stop, column] = indicator[:, 0]
            event_slices[event_name] = (start, stop)
            start = stop

        dataset = IODataset()
        dataset.add_input_group(
            input_data,
            variable_names=variable_names,
            variable_name_to_n_components={
                name: variable_sizes[name] for name in variable_names
            },
        )
        dataset.add_output_group(
            output_data,
            variable_names=event_names,
            variable_name_to_n_components=dict.fromkeys(event_names, 1),
        )
        dataset.misc["event_slices"] = event_slices
        return dataset

    def compute_indices(
        self,
        output_names: str | Iterable[str] = (),
        algo: ROSobolAnalysis.Algorithm | None = None,
        confidence_level: float = 0.95,
        use_asymptotic_distributions: bool = True,
        n_replicates: int = 100,
        seed: int | None = default_seed,
    ) -> SobolIndicesEstimatorMixin.SensitivityIndices:
        """
        Args:
            algo: The name of the algorithm
                to estimate the Sobol' indices from the importance-sampling samples.
                All the algorithms assume a pick-and-freeze design,
                except `Rank`, which assumes independent samples.
                If `None`,
                use `Saltelli` or `Rank` according to the design.
            confidence_level: The confidence level
                of the confidence intervals associated with the estimates.
            use_asymptotic_distributions: Whether to compute the confidence intervals
                using the asymptotic distributions; otherwise, use the bootstrap method.
                When the algorithm is `Algorithm.RANK` (or `"Rank"`),
                the confidence intervals can only be estimated via bootstrap,
                and so, this argument is ignored.
            n_replicates: The number of bootstrap replicates
                used for the computation of the confidence intervals.
            seed: The seed of the bootstrap.
                If `None`, the bootstrap intervals are not reproducible.

        Raises:
            ValueError: If `Rank` is used with a pick-and-freeze design,
                if another algorithm is used with non-pick-and-freeze samples
                or if the bootstrap is used with less than one replicate.
        """  # noqa: D205, D212, D415
        dataset = self.dataset
        use_pick_and_freeze = dataset.misc.get("use_pick_and_freeze", False)
        algo = self._select_sobol_algorithm(algo, use_pick_and_freeze)
        output_names = self._get_output_names(output_names)
        sample_size_per_event = dataset.misc["sample_size"]
        design_point_per_event = dataset.misc["design_point"]
        compute_second_order = dataset.misc.get("eval_second_order", False)
        event_slices = dataset.misc["event_slices"]
        # Each event has its own design stored in its own row range,
        # so the input and output samples are sliced event by event.
        all_input_data = dataset.get_view(
            group_names=dataset.input_group, variable_names=self._input_names
        ).to_numpy(dtype=float)
        self._output_name_to_estimators = {}
        for output_name in output_names:
            estimators = self._output_name_to_estimators.setdefault(output_name, [])
            start, stop = event_slices[output_name]
            indicator = dataset.get_view(
                group_names=dataset.output_group, variable_names=output_name
            ).to_numpy(dtype=float)[start:stop, 0]
            # The estimators divide by the variance of the indicator
            # over the rows of the A block only
            # (over all the rows for the rank-based estimator,
            # whose sample size is the number of rows),
            # so a design whose failing rows all sit in the other blocks
            # would make every index NaN: skip the event.
            # This guard does not make every index defined:
            # the Martinez estimator also divides by the variances
            # of the other blocks, see the warnings below.
            sample_size = sample_size_per_event[output_name]
            if indicator[:sample_size].var() == 0.0:
                estimators.append(None)
                continue

            estimator = ISSobolIndicesEstimator(
                algo,
                all_input_data[start:stop],
                indicator,
                design_point_per_event[output_name],
                sample_size,
                compute_second_order,
                confidence_level,
                use_asymptotic_distributions,
                n_replicates,
                seed,
            )
            self.__warn_about_undefined_indices(
                output_name, algo, estimator, n_replicates
            )
            estimators.append(estimator)

        # Use the variance of each estimator, i.e. the very quantity
        # its indices were divided by, rather than the probability
        # estimated over all the rows of the design.
        self._set_output_variances({
            event_name: array([
                0.0 if estimator is None else estimator.variance
                for estimator in event_estimators
            ])
            for event_name, event_estimators in self._output_name_to_estimators.items()
        })

        if algo == self.Algorithm.RANK:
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

    @staticmethod
    def __warn_about_undefined_indices(
        output_name: str,
        algo: ROSobolAnalysis.Algorithm,
        estimator: ISSobolIndicesEstimator,
        n_replicates: int,
    ) -> None:
        """Log a warning when an estimator has undefined indices or replicates.

        Args:
            output_name: The name of the event.
            algo: The Sobol' estimation algorithm.
            estimator: The estimator of the event.
            n_replicates: The number of bootstrap replicates.
        """
        if (
            isnan(estimator.first_order_indices).any()
            or isnan(estimator.total_order_indices).any()
        ):
            logger.warning(
                "Some Sobol' indices of the event %r are undefined "
                "with the %s algorithm: "
                "the indicator is constant over a block of the design "
                "that the estimator divides by; "
                "they are set to NaN.",
                output_name,
                algo,
            )

        if estimator.n_degenerate_replicates > 0:
            logger.warning(
                "%s of the %s bootstrap replicates of the event %r "
                "were discarded with the %s algorithm "
                "because the indicator was constant over a resampled block; "
                "the confidence intervals use the other replicates.",
                estimator.n_degenerate_replicates,
                n_replicates,
                output_name,
                algo,
            )

    def _get_plot_title(self, output_name: str, output_component: int) -> str:
        """Return the default plot title for an event.

        Args:
            output_name: The name of the event.
            output_component: The component of the event (always 0, as an event is
                scalar).

        Returns:
            The default plot title.
        """
        return f"Sobol' indices for the event {output_name!r}"

    def _get_plot_subtitle(self, output_name: str, output_component: int) -> str:
        """Return the plot subtitle for an event.

        The subtitle displays the estimated probability of the event.

        Args:
            output_name: The name of the event.
            output_component: The component of the event (always 0, as an event is
                scalar).

        Returns:
            The plot subtitle.
        """
        probability = self.dataset.misc["probability"][output_name]
        return f"P={probability:.1e}"
