"""Static index check for the six-wall servo kernels."""

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu]

ENGINE_KERNEL = Path(__file__).resolve().parents[3] / "src" / "dem" / "engines" / "EngineKernel.py"
SERVO_KERNELS = ("engine_sole_consol_ss", "engine_consol_ss", "engine_sole_shear_ss", "engine_shear_ss")


def _servo_indices(function):
    return {
        node.slice.value
        for node in ast.walk(function)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "servo"
        and isinstance(node.slice, ast.Constant)
    }


@pytest.mark.parametrize("kernel_name", SERVO_KERNELS)
def test_servo_kernels_index_only_the_six_box_walls(kernel_name):
    tree = ast.parse(ENGINE_KERNEL.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == kernel_name)

    assert _servo_indices(function) <= set(range(6))
