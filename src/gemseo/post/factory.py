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
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""A factory of post-processors."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Final

from gemseo.core.base_factory import BaseFactory
from gemseo.post.core.base_post import BasePost

if TYPE_CHECKING:
    from gemseo.dataset.optimization_dataset import OptimizationDataset
    from gemseo.optimization.problem import OptimizationProblem
    from gemseo.post.core.base_post_settings import BasePostSettings


class PostFactory(BaseFactory[BasePost[Any]]):
    """A factory of post-processors."""

    _class: ClassVar[type[BasePost]] = BasePost
    _package_names: ClassVar[tuple[str, ...]] = ("gemseo.post",)

    def execute(
        self,
        opt_problem: OptimizationProblem | OptimizationDataset,
        settings: BasePostSettings,
    ) -> BasePost[Any]:
        """Post-process an optimization problem or an optimization dataset.

        Args:
            opt_problem: The optimization problem
                or the optimization dataset
                to be post-processed.
            settings: The post-processor settings.

        Returns:
            The post-processor.
        """
        post = self.create(settings.target_class_name, opt_problem)
        post.execute(settings=settings)
        return post


post_factory: Final[PostFactory] = PostFactory()
"""The factory for `BasePost` objects."""
