"""Boundary interpolation and its gradient must agree at decimal grid endpoints."""

import numpy as np
import pytest
import taichi as ti

from src.utils.ShapeFunctions import (
    shape_bspline_q,
    g_shape_bspline_q,
    shape_bspline_c,
    g_shape_bspline_c,
    shape_bspline_c_thb,
    g_shape_bspline_c_thb,
)


@pytest.mark.parametrize(
    "boundary,edge,weight,gradient", [(1, 0.0, 1.0, -1.0), (2, -1.0, 0.0, 1.0), (3, 1.0, 0.0, -1.0), (4, 0.0, 1.0, 1.0)]
)
@pytest.mark.parametrize("family", ["quadratic", "cubic", "thb"])
def test_quadratic_boundary_value_and_gradient_resist_roundoff(
    taichi_runtime, boundary, edge, weight, gradient, family
):
    result = ti.Vector.field(2, ti.f64, shape=())

    @ti.kernel
    def sample(position: ti.f64):
        if ti.static(family == "quadratic"):
            result[None] = ti.Vector(
                [shape_bspline_q(position, 0.2, 200.0, boundary), g_shape_bspline_q(position, 0.2, 200.0, boundary)]
            )
        elif ti.static(family == "cubic"):
            result[None] = ti.Vector(
                [shape_bspline_c(position, 0.2, 200.0, boundary), g_shape_bspline_c(position, 0.2, 200.0, boundary)]
            )
        else:
            ntype = ti.static({1: 1, 2: 2, 3: 8, 4: 9}[boundary])
            result[None] = ti.Vector(
                [
                    shape_bspline_c_thb(position, 0.2, 0.005, 0, ntype),
                    g_shape_bspline_c_thb(position, 0.2, 0.005, 0, ntype),
                ]
            )

    endpoint = 0.2 + edge / 200.0
    for position in [endpoint, np.nextafter(endpoint, -np.inf), np.nextafter(endpoint, np.inf)]:
        sample(position)
        np.testing.assert_allclose(result[None], [weight, gradient * 200.0], atol=1e-12, rtol=0.0)
    sample(endpoint + (-1.0 if boundary in [1, 2] else 1.0) * 0.0001)
    np.testing.assert_array_equal(result[None], [0.0, 0.0])


@pytest.mark.parametrize("cubic", [False, True])
@pytest.mark.parametrize("boundary", [1, 2, 3, 4])
def test_float32_decimal_wall_endpoints(taichi_runtime, cubic, boundary):
    value, gradient = (shape_bspline_c, g_shape_bspline_c) if cubic else (shape_bspline_q, g_shape_bspline_q)
    result = ti.Vector.field(2, ti.f32, shape=())

    @ti.kernel
    def evaluate():
        step = ti.cast(0.1, ti.f32)
        wall = ti.cast(0.7, ti.f32)
        row = 7
        if ti.static(boundary == 2):
            row = 8
        elif ti.static(boundary == 3):
            row = 6
        node = ti.cast(row, ti.f32) * step
        result[None] = ti.Vector([value(wall, node, 1 / step, boundary), gradient(wall, node, 1 / step, boundary)])

    evaluate()
    expected = [1, -10] if boundary == 1 else [0, 10] if boundary == 2 else [0, -10] if boundary == 3 else [1, 10]
    np.testing.assert_allclose(result[None], expected, atol=2e-5, rtol=0)
