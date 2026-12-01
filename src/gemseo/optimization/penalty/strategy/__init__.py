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
r"""The penalty strategies.

A penalty strategy applies to one or several penalties $P_i$,
which are non-negative functions created by a penalty driver.
It holds the rule updating their coefficients $\mu_i$
from one sub-problem to the next,
builds the term that modifies the objective of a sub-problem
and tells whether its penalties are small enough.
"""

from __future__ import annotations
