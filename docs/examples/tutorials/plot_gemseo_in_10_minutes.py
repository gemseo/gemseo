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
"""# GEMSEO in 10 minutes

## Goal

This is a short introduction to GEMSEO, geared mainly for new users.
In this tutorial,
you will walk through a classic use of GEMSEO
on a simple analytic Multi-disciplinary Design Optimization (MDO) problem,
meeting its main elements on the way:

- disciplines created from Python functions,
- a design space,
- an MDO scenario with an objective and constraints,
- the execution of this scenario,
- the post-processing and the export of its results.

Each of these elements has a tutorial of its own to go further.
"""

from __future__ import annotations

from math import exp

from gemseo import generate_n2_plot
from gemseo.discipline import AutoPyDiscipline
from gemseo.optimization import SLSQP_Settings
from gemseo.post import OptHistoryView_Settings
from gemseo.scenario import MDOScenario
from gemseo.space import DesignSpace

# %%
# ## Step 1 — Create the disciplines from Python functions
#
# This tutorial considers the [Sellar's problem][concept-sellars-problem].
# It is composed of two disciplines and an objective function.
# As they are expressed analytically,
# you can write them as simple Python functions
# which take as parameters the design variables and the coupling variables.
# The returned values may be the outputs of a discipline,
# the values of the constraints or the value of the objective function.
# Their definitions read:


def f_sellar_system(x_local=1.0, x_shared_2=3.0, y_1=1.0, y_2=1.0):
    """Compute the values of the objective and constraints.

    Args:
        x_local: The value of the local design variable.
        x_shared_2: The value of the second shared design variable.
        y_1: The value of the first coupling variable.
        y_2: The value of the second coupling variable.

    Returns:
        The values of the objective and constraints.
    """
    obj = x_local**2 + x_shared_2 + y_1**2 + exp(-y_2)
    c_1 = 3.16 - y_1**2
    c_2 = y_2 - 24.0
    return obj, c_1, c_2


def f_sellar_1(x_local=1.0, y_2=1.0, x_shared_1=1.0, x_shared_2=3.0):
    """Compute the value of the first coupling variable.

    Args:
        x_local: The value of the local design variable.
        y_2: The value of the second coupling variable.
        x_shared_1: The value of the first shared design variable.
        x_shared_2: The value of the second shared design variable.

    Returns:
        The value of the first coupling variable.
    """
    y_1 = (x_shared_1**2 + x_shared_2 + x_local - 0.2 * y_2) ** 0.5
    return y_1


def f_sellar_2(y_1=1.0, x_shared_1=1.0, x_shared_2=3.0):
    """Compute the value of the second coupling variable.

    Args:
        y_1: The value of the first coupling variable.
        x_shared_1: The value of the first shared design variable.
        x_shared_2: The value of the second shared design variable.

    Returns:
        The value of the second coupling variable.
    """
    y_2 = abs(y_1) + x_shared_1 + x_shared_2
    return y_2


# %%
# The [AutoPyDiscipline][gemseo.discipline.auto_py.AutoPyDiscipline]
# converts each of these Python functions
# into a GEMSEO [Discipline][gemseo.core.discipline.discipline.Discipline]
# from a reference to the function only.
# GEMSEO handles the wrapping and the grammar creation under the hood:

disc_sellar_system = AutoPyDiscipline(f_sellar_system)

disc_sellar_1 = AutoPyDiscipline(f_sellar_1)

disc_sellar_2 = AutoPyDiscipline(f_sellar_2)

# %%
# You then create a list of disciplines,
# which will be used later to create an
# [MDOScenario][gemseo.scenario.mdo.MDOScenario]:
disciplines = [disc_sellar_system, disc_sellar_1, disc_sellar_2]

# %%
# You can quickly access the most relevant information of any discipline
# (name, inputs and outputs)
# with its string representation:
disc_sellar_1

# %%
# Moreover,
# you can get the default input values of a discipline
# with the attribute
# [Discipline.default_input_data][gemseo.core.discipline.discipline.Discipline.default_input_data].
# GEMSEO stores the numerical data in NumPy arrays;
# if you are not comfortable with NumPy,
# have a look at the
# [NumPy quickstart tutorial](https://numpy.org/doc/stable/user/quickstart.html).
disc_sellar_1.default_input_data

# %%
# You may also be interested in plotting the couplings of your disciplines.
# A quick way of getting this information is the high-level function
# [generate_n2_plot()][gemseo.generate_n2_plot].
# The [coupling visualization][concept-coupling-visualization] page
# explains this N2 chart in detail.
generate_n2_plot(disciplines, save=False, show=True)

# %%
# !!! note
#
#     For the sake of clarity, these disciplines are overly simple.
#     Yet, GEMSEO enables the definition of much more complex disciplines,
#     such as wrappers of COTS.
#     Check out the other [discipline examples][disciplines-examples] and
#     the [publications](https://gemseo.gitlab.io/dev/gemseo-org/develop/publications) for more information.
#
# You can also define a discipline
# by subclassing [Discipline][gemseo.core.discipline.discipline.Discipline]
# and implementing its constructor and its `_run()` method by hand.
# It takes more time, but it provides more flexibility and more options.
#
# !!! explanations
#     - [Discipline][concept-discipline]
#     - [Grammar][concept-grammars]
#     - [Coupled systems][concept-coupled-systems]
#
# !!! tutorial
#     - [Create your first discipline][create-your-first-discipline]

# %%
# ## Step 2 — Define the design space
#
# An [MDOScenario][gemseo.scenario.mdo.MDOScenario] needs a design space,
# defined by a [DesignSpace][gemseo.space.design.DesignSpace] object:

design_space = DesignSpace()
design_space.add_real_variable("x_local", lower_bound=0.0, upper_bound=10.0, value=1.0)
design_space.add_real_variable(
    "x_shared_1", lower_bound=-10.0, upper_bound=10.0, value=4.0
)
design_space.add_real_variable(
    "x_shared_2", lower_bound=0.0, upper_bound=10.0, value=3.0
)
design_space.add_real_variable("y_1", lower_bound=-100.0, upper_bound=100.0, value=1.0)
design_space.add_real_variable("y_2", lower_bound=-100.0, upper_bound=100.0, value=1.0)
design_space

# %%
# !!! explanations
#     - [The design space][concept-design-space]
#
# !!! tutorial
#     - [Create a design space][create-a-design-space]

# %%
# ## Step 3 — Create the MDO scenario
#
# Once the disciplines and the design space have been defined,
# you can create your MDO scenario
# by instantiating an [MDOScenario][gemseo.scenario.mdo.MDOScenario].
# In this simple example,
# you are using the default formulation, Multiple Disciplinary Feasible (MDF),
# whose MDA chain solves the couplings with the Jacobi method.
# The objective is the output `obj`:

scenario = MDOScenario(disciplines, design_space)
scenario.add_objective("obj")

# %%
# Most MDO problems have constraints.
# Your problem has two inequality constraints,
# and their declaration reads:

scenario.add_constraint("c_1", constraint_type="ineq")
scenario.add_constraint("c_2", constraint_type="ineq")

# %%
# Note that you have defined neither a workflow nor a dataflow.
# By design, there is no need to define them explicitly in GEMSEO:
#
# - the workflow is determined from the MDO formulation used,
# - the dataflow is determined from the variable names used in the disciplines.
#   Then, it is of utmost importance to be consistent
#   while choosing and using the variable names in the disciplines.
#
# !!! warning
#
#     As the workflow and the dataflow are implicitly determined by GEMSEO,
#     set-up errors may easily occur.
#     Although it is not performed in this example,
#     it is strongly advised to
#
#     - check the interfaces between the disciplines using an N2 diagram,
#     - check the MDO process using an XDSM representation.
#
# !!! explanations
#     - [Scenarios][concept-scenarios]
#     - [MDO formulations][concept-mdo-formulations]
#     - [The MDF formulation][concept-the-mdf-formulation]
#
# !!! tutorial
#     - [Solve the couplings with an MDA][solve-the-couplings-with-an-mda]

# %%
# ## Step 4 — Execute the scenario
#
# The scenario is now complete and ready to be executed.
# When running the optimization process,
# you can choose the optimization algorithm
# and the maximum number of iterations to perform.
# The execution of the scenario reads:

scenario.execute(SLSQP_Settings(max_iter=10))

# %%
# The optimizer stops before the maximum number of iterations,
# as successive values of the objective are close enough.
# The standard output above shows the optimization problem,
# the progress of the iterations and the optimal solution.
#
# !!! note
#
#     GEMSEO provides you with a lot of optimization algorithms and options.
#     The [optimization catalog](https://gemseo.org/more_on/catalogs/optimization/)
#     lists the algorithms available in GEMSEO.
#
# !!! explanations
#     - [Optimizers][concept-optimizers]
#
# !!! tutorial
#     - [Execute your first multidisciplinary optimization][execute-your-first-multidisciplinary-optimization]

# %%
# ## Step 5 — Post-process and export the results
#
# Post-processors such as plots exhibiting the evolutions of the objective function,
# the design variables or the constraints can be extremely useful.
# The following plots show the convergence of the objective function,
# of the design variables and of the inequality constraints.
# Many other post-processors are available in GEMSEO;
# [this page][how-to-post-process] describes them.

scenario.post_process(OptHistoryView_Settings(save=False, show=True))

# %%
# !!! note
#
#     Such post-processors can be exported in PDF format,
#     by setting `save` to `True` and potentially additional settings
#     (see the [post_process()][gemseo.scenario.mdo.MDOScenario.post_process] options).
#
# After the execution of the scenario,
# you may want to export your data to use it elsewhere.
# The method [to_dataset()][gemseo.scenario.mdo.MDOScenario.to_dataset]
# exports your results to a [Dataset][gemseo.dataset.dataset.Dataset],
# the basic GEMSEO class to store data.
dataset = scenario.to_dataset("a_name_for_my_dataset")

# %%
# !!! explanations
#     - [Post-processors][concept-post-processor]
#     - [Dataset][concept-dataset]
#
# !!! tutorial
#     - [Manipulate a dataset][manipulate-a-dataset]

# %%
# ## Key takeaways
#
# - An [AutoPyDiscipline][gemseo.discipline.auto_py.AutoPyDiscipline]
#   turns a Python function into a discipline.
# - The couplings between disciplines come from the names of their variables;
#   no workflow or dataflow has to be defined.
# - An [MDOScenario][gemseo.scenario.mdo.MDOScenario] gathers the disciplines,
#   the design space, the objective and the constraints;
#   its MDO formulation, MDF by default, builds the process.
# - After the execution,
#   [post_process()][gemseo.scenario.mdo.MDOScenario.post_process] plots the results
#   and [to_dataset()][gemseo.scenario.mdo.MDOScenario.to_dataset] exports them.
#
# ## How-to guides
#
# For further information,
# please refer to the following how-to guides:
#
# - [Use a Python function][use-a-python-function],
# - [Generate the N2 chart][generate-the-n2-chart],
# - [Post-process a scenario][post-process-a-scenario],
# - [Convert a database to a dataset][convert-a-database-to-a-dataset].
