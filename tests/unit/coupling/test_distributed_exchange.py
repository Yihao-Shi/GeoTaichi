"""Exercise distributed pack/reduce/unpack methods without CUDA or NCCL."""

import numpy as np
import pytest

from src.mpm.DistributedMPM import DistributedMPM
from src.mpdem.DistributedLSDEM import DistributedLSDEM


@pytest.mark.parametrize("exchange_type", [DistributedMPM, DistributedLSDEM])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("force", [False, True])
def test_grid_exchange_preserves_layout_and_unexchanged_fields(
    taichi_runtime, monkeypatch, exchange_type, dimension, force
):
    ti = taichi_runtime
    exchange = object.__new__(exchange_type)
    exchange.node = ti.types.struct(
        m=ti.f64, momentum=ti.types.vector(dimension, ti.f64), force=ti.types.vector(dimension, ti.f64)
    ).field(shape=(3, 2))
    mass = np.arange(6, dtype=float).reshape(3, 2) + 0.25
    momentum = np.arange(6 * dimension, dtype=float).reshape(3, 2, dimension) - 3.5
    forces = -2 * momentum + 11
    exchange.node.m.from_numpy(mass)
    exchange.node.momentum.from_numpy(momentum)
    exchange.node.force.from_numpy(forces)
    exchange.dimension = dimension
    exchange.mass_momentum = np.empty((6, dimension + 1))
    exchange.force = np.empty((6, dimension))
    packed = forces.reshape(6, dimension) if force else np.column_stack((mass.ravel(), momentum.reshape(6, dimension)))
    peer = np.arange(packed.size, dtype=float).reshape(packed.shape) + 7

    def sum_peer(values):
        np.testing.assert_array_equal(values, packed)
        values += peer

    monkeypatch.setattr(exchange, "_sum", sum_peer)
    exchange.reduce_grid(force)
    if force:
        np.testing.assert_array_equal(exchange.node.force.to_numpy(), (packed + peer).reshape(3, 2, dimension))
        np.testing.assert_array_equal(exchange.node.m.to_numpy(), mass)
        np.testing.assert_array_equal(exchange.node.momentum.to_numpy(), momentum)
    else:
        np.testing.assert_array_equal(exchange.node.m.to_numpy(), (packed + peer)[:, 0].reshape(3, 2))
        np.testing.assert_array_equal(
            exchange.node.momentum.to_numpy(), (packed + peer)[:, 1:].reshape(3, 2, dimension)
        )
        np.testing.assert_array_equal(exchange.node.force.to_numpy(), forces)


@pytest.mark.parametrize("exchange_type", [DistributedMPM, DistributedLSDEM])
@pytest.mark.parametrize("width", [0, 3])
def test_field_exchange_flattens_indices_and_reuses_buffer(taichi_runtime, monkeypatch, exchange_type, width):
    ti = taichi_runtime
    exchange = object.__new__(exchange_type)
    exchange.buffers = {}
    field = ti.field(ti.f64, shape=(2, 3)) if width == 0 else ti.Vector.field(width, ti.f64, shape=(2, 3))
    initial = np.arange(6 * max(1, width), dtype=float).reshape((2, 3) if width == 0 else (2, 3, width)) - 2
    field.from_numpy(initial)
    allocations = []

    def allocate(shape, dtype):
        assert dtype == ti.f64
        allocations.append(shape)
        return np.empty(shape)

    monkeypatch.setattr(exchange, "_buffer", allocate)
    for step in range(2):
        expected = (initial + step).reshape(6, max(1, width))

        def sum_peer(values):
            np.testing.assert_array_equal(values, expected)
            values += 1

        monkeypatch.setattr(exchange, "_sum", sum_peer)
        exchange.sum_field(field)
        np.testing.assert_array_equal(field.to_numpy(), initial + step + 1)
    assert allocations == [(6, max(1, width))]


def test_rigid_exchange_preserves_force_torque_order(taichi_runtime, monkeypatch):
    ti = taichi_runtime
    exchange = object.__new__(DistributedLSDEM)
    exchange.rigid = ti.types.struct(
        contact_force=ti.types.vector(3, ti.f64), contact_torque=ti.types.vector(3, ti.f64), m=ti.f64
    ).field(shape=3)
    force = np.arange(9, dtype=float).reshape(3, 3) - 4
    torque = 10 + 2 * force
    mass = np.arange(3, dtype=float) + 1
    exchange.rigid.contact_force.from_numpy(force)
    exchange.rigid.contact_torque.from_numpy(torque)
    exchange.rigid.m.from_numpy(mass)
    exchange.reactions = np.empty((3, 6))
    packed = np.column_stack((force, torque))
    peer = np.arange(18, dtype=float).reshape(3, 6) - 7

    def sum_peer(values):
        np.testing.assert_array_equal(values, packed)
        values += peer

    monkeypatch.setattr(exchange, "_sum", sum_peer)
    exchange.reduce_reactions()
    np.testing.assert_array_equal(exchange.rigid.contact_force.to_numpy(), force + peer[:, :3])
    np.testing.assert_array_equal(exchange.rigid.contact_torque.to_numpy(), torque + peer[:, 3:])
    np.testing.assert_array_equal(exchange.rigid.m.to_numpy(), mass)
