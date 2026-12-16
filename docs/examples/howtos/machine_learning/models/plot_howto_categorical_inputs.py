# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This work is licensed under a BSD 0-Clause License.
#
# Permission to use, copy, modify, and/or distribute this software
# for any purpose with or without fee is hereby granted.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL
# WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL
# THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT,
# OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING
# FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
# NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION
# WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
"""# Train a surrogate model with categorical inputs

## Problem

You want to replace a discipline by a surrogate model,
but some of its inputs are categorical, e.g. a material,
and take labels instead of numbers.

## Solution

Sample the discipline with a DOE
over a design space defining the categorical variables,
export the results with `to_dataset()`
and train a supervised model on this dataset.
The model detects the categorical inputs from the design space
that the dataset stores in `misc["input_space"]`;
it does not detect them in a dataset built by hand.
[OTGaussianProcessRegressor][gemseo.machine_learning.regression.model.ot_gpr.OTGaussianProcessRegressor]
handles them best,
as it does not assume an order of the labels
(see [Categorical inputs][machine-learning-categorical-inputs]).

## Step-by-step guide
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from numpy import array
from numpy import full
from numpy import linspace
from numpy import ndarray
from numpy import newaxis
from numpy import sin

from gemseo.discipline import Discipline
from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.machine_learning.regression.model import OTGaussianProcessRegressor
from gemseo.scenario import EvaluationScenario
from gemseo.space import DesignSpace

if TYPE_CHECKING:
    from gemseo.util.typing import StrKeyMapping

# %%
# ### Prerequisites
#
# This how-to needs a discipline with a categorical input,
# here $y = \sin(6x) + o(m)$
# where the offset $o(m)$ depends on the material $m$,
# and a design space defining this input as a categorical variable.
offsets = {"steel": 0.0, "aluminium": 1.0, "titanium": -1.0}


class MaterialDiscipline(Discipline):
    """A discipline computing `y` from `x` and a material label."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self.io.input_grammar.update_from_types({"x": ndarray, "material": str})
        self.io.output_grammar.update_from_types({"y": ndarray})
        self.io.input_grammar.defaults = {"x": array([0.5]), "material": "steel"}

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        return {"y": sin(6 * input_data["x"]) + offsets[input_data["material"]]}


design_space = DesignSpace()
design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
design_space.add_categorical_variable("material", tuple(offsets))

# %%
# It also needs a training dataset
# exported from a DOE over this design space with `to_dataset()`.
# This dataset stores the labels of the categorical variable
# and the design space in `misc["input_space"]`.
scenario = EvaluationScenario([MaterialDiscipline()], design_space)
scenario.add_observable("y")
scenario.execute(OT_OPT_LHS_Settings(n_samples=15))
training_dataset = scenario.to_dataset()
training_dataset.head()

# %%
# ### 1. Train the surrogate model
model = OTGaussianProcessRegressor(training_dataset)
model.learn()

# %%
# ### 2. Predict from labels or positions
#
# The position of a label is its index in the design space,
# e.g. 2 for `"titanium"`.
# A [SurrogateDiscipline][gemseo.discipline.surrogate.SurrogateDiscipline]
# built from this model also accepts either.
model.predict({"x": array([0.2]), "material": array(["titanium"])})

# %%
model.predict({"x": array([0.2]), "material": array([2])})

# %%
# ### 3. Plot the predictions
#
# Predict `y` over a grid of `x` for each material,
# with the 95% confidence interval of the Gaussian process,
# i.e. the prediction plus or minus 1.96 standard deviations,
# and compare with the training samples.
x_values = linspace(0.0, 1.0, 100)[:, newaxis]
x_samples = training_dataset.get_view(variable_names="x").to_numpy().ravel()
y_samples = training_dataset.get_view(variable_names="y").to_numpy().ravel()
material_samples = (
    training_dataset.get_view(variable_names="material").to_numpy().ravel()
)
fig, ax = plt.subplots()
for material in offsets:
    input_data = {"x": x_values, "material": full((len(x_values), 1), material)}
    mean = model.predict(input_data)["y"].ravel()
    half_width = 1.96 * model.predict_std(input_data).ravel()
    line = ax.plot(x_values, mean, label=material)[0]
    ax.fill_between(
        x_values.ravel(),
        mean - half_width,
        mean + half_width,
        color=line.get_color(),
        alpha=0.2,
    )
    is_material = material_samples == material
    ax.plot(x_samples[is_material], y_samples[is_material], "o", color=line.get_color())

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
plt.show()

# %%
# ## Summary
#
# A supervised model trained on a dataset exported from a DOE
# handles the categorical inputs of this DOE:
# it learns on the positions of their labels
# and predicts from labels or positions.
#
# ## One step further
#
# `OTGaussianProcessRegressor` maps each label to a point of a latent space,
# whose dimension is set by the `latent_dimension` setting
# of [OTGaussianProcessRegressor_Settings][gemseo.machine_learning.regression.model.ot_gpr_settings.OTGaussianProcessRegressor_Settings].
# Other regressors also accept categorical inputs
# but treat the positions of the labels as numbers.
