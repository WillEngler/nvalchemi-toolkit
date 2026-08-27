# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Backend-neutral velocity Verlet NVE integrator ops.

Defines ``nvalchemi::vv_position_update`` and
``nvalchemi::vv_velocity_finalize`` as ``torch.library.custom_op``
operations.  The op definitions carry no backend code: concrete kernels
are attached per device key via ``torch.library.register_kernel``.  The
built-in Warp backend (wrapping
:mod:`nvalchemiops.dynamics.integrators.velocity_verlet`) is registered
for ``cpu``/``cuda`` when Warp is usable on this torch build; external
packages may register kernels for other device keys (or override these)
using the same mechanism.  See
:data:`nvalchemi.dynamics._ops._bridge.OPS_BACKEND_ENV_VAR` for forced
routing.

Functions
---------
vv_position_update
    First half-step: update positions and half-step velocities using
    current forces.
vv_velocity_finalize
    Second half-step: finalize velocities using new forces after the
    force evaluation.
"""

from __future__ import annotations

import torch
import torch.library

from nvalchemi.dynamics._ops._bridge import OPS_BACKEND_ENV_VAR, use_warp_backend

__all__ = ["vv_position_update", "vv_velocity_finalize"]


def _no_backend_error(op_name: str, device: torch.device) -> NotImplementedError:
    """Build the error raised when no kernel is registered for *device*."""
    return NotImplementedError(
        f"No kernel registered for nvalchemi::{op_name} on device "
        f"'{device.type}'. The built-in Warp backend covers cpu/cuda on "
        "non-ROCm torch builds; other devices need an external backend "
        "package that calls torch.library.register_kernel("
        f'"nvalchemi::{op_name}", ...). Routing can be forced with the '
        f"{OPS_BACKEND_ENV_VAR} environment variable."
    )


@torch.library.custom_op(
    "nvalchemi::vv_position_update", mutates_args={"positions", "velocities"}
)
def vv_position_update(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    forces: torch.Tensor,
    masses: torch.Tensor,
    dt: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    r"""Velocity Verlet position update (first half-step).

    Computes :math:`r(t+dt) = r(t) + v(t)\,dt + 0.5\,(F/m)\,dt^{2}` and the
    half-step velocity :math:`v(t+dt/2) = v(t) + 0.5\,(F/m)\,dt`.
    Modifies *positions* and *velocities* in-place.  Atoms with
    non-positive mass are propagated with zero acceleration.

    This signature is the backend contract: flat batched tensors, a
    per-system ``[M]`` timestep gathered through int32 *batch_idx*,
    in-place mutation, and no return value.  Backends attach via
    ``torch.library.register_kernel``.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions ``[N, 3]``, float32 or float64.
    velocities : torch.Tensor
        Atomic velocities ``[N, 3]``, same dtype as *positions*.
    forces : torch.Tensor
        Atomic forces ``[N, 3]``, same dtype as *positions*.
    masses : torch.Tensor
        Atomic masses ``[N]``, same dtype as *positions*.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype as *positions*.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    """
    raise _no_backend_error("vv_position_update", positions.device)


@vv_position_update.register_fake
def _vv_position_update_fake(
    positions, velocities, forces, masses, dt, batch_idx
) -> None:
    pass


@torch.library.custom_op("nvalchemi::vv_velocity_finalize", mutates_args={"velocities"})
def vv_velocity_finalize(
    velocities: torch.Tensor,
    forces_new: torch.Tensor,
    masses: torch.Tensor,
    dt: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    r"""Velocity Verlet velocity finalize (second half-step).

    Computes :math:`v(t+dt) = v(t+dt/2) + 0.5\,(F_\mathrm{new}/m)\,dt` using the
    forces evaluated at the updated positions.
    Modifies *velocities* in-place.  Atoms with non-positive mass are
    propagated with zero acceleration.

    This signature is the backend contract; see :func:`vv_position_update`.

    Parameters
    ----------
    velocities : torch.Tensor
        Half-step velocities ``[N, 3]``, float32 or float64.
    forces_new : torch.Tensor
        Forces at updated positions ``[N, 3]``, same dtype.
    masses : torch.Tensor
        Atomic masses ``[N]``, same dtype.
    dt : torch.Tensor
        Per-system timestep ``[M]``, same dtype.
    batch_idx : torch.Tensor
        Per-atom system index ``[N]``, int32, non-decreasing.
    """
    raise _no_backend_error("vv_velocity_finalize", velocities.device)


@vv_velocity_finalize.register_fake
def _vv_velocity_finalize_fake(velocities, forces_new, masses, dt, batch_idx) -> None:
    pass


if use_warp_backend():
    import warp as wp
    from nvalchemiops.dynamics.integrators import (
        velocity_verlet_position_update as _vv_pos_update,
    )
    from nvalchemiops.dynamics.integrators import (
        velocity_verlet_velocity_finalize as _vv_vel_finalize,
    )

    from nvalchemi.dynamics._ops._bridge import _scalar_type, _vec_type

    @torch.library.register_kernel("nvalchemi::vv_position_update", ("cpu", "cuda"))
    def _vv_position_update_warp(
        positions: torch.Tensor,
        velocities: torch.Tensor,
        forces: torch.Tensor,
        masses: torch.Tensor,
        dt: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> None:
        """Warp kernel launch for ``nvalchemi::vv_position_update``."""
        dtype = positions.dtype
        vec_t = _vec_type(dtype)
        scl_t = _scalar_type(dtype)
        _vv_pos_update(
            wp.from_torch(positions, dtype=vec_t),
            wp.from_torch(velocities, dtype=vec_t),
            wp.from_torch(forces, dtype=vec_t),
            wp.from_torch(masses, dtype=scl_t),
            wp.from_torch(dt, dtype=scl_t),
            batch_idx=wp.from_torch(batch_idx, dtype=wp.int32),
        )

    @torch.library.register_kernel("nvalchemi::vv_velocity_finalize", ("cpu", "cuda"))
    def _vv_velocity_finalize_warp(
        velocities: torch.Tensor,
        forces_new: torch.Tensor,
        masses: torch.Tensor,
        dt: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> None:
        """Warp kernel launch for ``nvalchemi::vv_velocity_finalize``."""
        dtype = velocities.dtype
        vec_t = _vec_type(dtype)
        scl_t = _scalar_type(dtype)
        _vv_vel_finalize(
            wp.from_torch(velocities, dtype=vec_t),
            wp.from_torch(forces_new, dtype=vec_t),
            wp.from_torch(masses, dtype=scl_t),
            wp.from_torch(dt, dtype=scl_t),
            batch_idx=wp.from_torch(batch_idx, dtype=wp.int32),
        )
