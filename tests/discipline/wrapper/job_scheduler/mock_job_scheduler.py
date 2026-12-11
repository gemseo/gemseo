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
#    INITIAL AUTHORS - API and implementation and/or documentation
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""A mock for the job scheduler executable."""

from __future__ import annotations

from subprocess import run

cmd = (
    r"gemseo-deserialize-run $discipline_path $inputs_path $outputs_path"
    r" $linearize $execute_at_linearize"
)

# The command is a shell command line built by the template of the job file.
result = run(cmd, capture_output=True, shell=True)  # noqa: S602
if result.returncode != 0:
    msg = (
        f"Failed to execute cmd {cmd}, Received stderr: {result.stdout}\n, "
        "stdout: {result.stderr}."
    )
    raise RuntimeError(msg)
