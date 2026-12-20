"""Physical, grid-aligned walls for the shared quadratic/cubic spline basis."""

import numpy as np
import taichi as ti
from src.utils.TypeDefinition import real


@ti.data_oriented
class BSplineBoundary:
    def __init__(self, dimension, planes=(), precision=real):
        self.dimension = dimension
        self.count = len(planes)
        self.geometry = tuple(planes)
        self.precision = precision
        self.roundoff = 8 * np.finfo(np.float64 if precision == ti.f64 else np.float32).eps
        record = ti.types.struct(
            lower=ti.types.vector(dimension, precision),
            upper=ti.types.vector(dimension, precision),
            point=ti.types.vector(dimension, precision),
            normal=ti.types.vector(dimension, precision),
            first=ti.i32,
            last=ti.i32,
        )
        self.planes = record.field(shape=max(1, self.count))
        for i, (lower, upper, point, normal, first, last) in enumerate(planes):
            self.planes[i] = dict(lower=lower, upper=upper, point=point, normal=normal, first=first, last=last)

    @ti.func
    def types(self, coordinate, inverse_size, original, body):
        result = ti.cast(original, ti.i32)
        for i in range(self.count):
            wall = self.planes[i]
            if wall.first <= body < wall.last:
                for axis in ti.static(range(self.dimension)):
                    if ti.abs(wall.normal[axis]) > 0.5:
                        inside = True
                        for tangent in ti.static(range(self.dimension)):
                            if tangent != axis:
                                halo = 2.0 / inverse_size[tangent]
                                inside = inside and wall.lower[tangent] - halo <= coordinate[tangent]
                                inside = inside and coordinate[tangent] <= wall.upper[tangent] + halo
                        distance = (coordinate[axis] - wall.point[axis]) * wall.normal[axis] * inverse_size[axis]
                        tolerance = ti.max(
                            1e-9,
                            self.roundoff
                            * ti.max(
                                1.0, ti.max(ti.abs(coordinate[axis]), ti.abs(wall.point[axis])) * inverse_size[axis]
                            ),
                        )
                        if inside:
                            if distance > tolerance:
                                result[axis] = 255
                            elif ti.abs(distance) < tolerance:
                                result[axis] = 1 if wall.normal[axis] < 0 else 4
                            elif ti.abs(distance + 1.0) < tolerance:
                                result[axis] = 2 if wall.normal[axis] < 0 else 3
        return result

    @ti.kernel
    def set_regular_types(self, grid_size: ti.template(), gnum: ti.template(), boundary_type: ti.template()):
        for node, body in boundary_type:
            remainder = node
            coordinate = ti.Vector.zero(self.precision, self.dimension)
            for axis in ti.static(range(self.dimension)):
                coordinate[axis] = (remainder % gnum[axis]) * grid_size[axis]
                remainder //= gnum[axis]
            boundary_type[node, body] = ti.cast(
                self.types(coordinate, 1.0 / grid_size, boundary_type[node, body], body), ti.u8
            )

    def set_thb_types(self, grid_size, coordinate, levels, types, body_count=1):
        if any(first > 0 or last < body_count for *_, first, last in self.geometry):
            raise ValueError("THB physical B-spline walls must be shared by all body grids")
        points, resolution, original = coordinate.to_numpy(), levels.to_numpy(), types.to_numpy()
        inverse = 2.0**resolution / np.asarray(grid_size)
        stored = {key: getattr(self.planes, key).to_numpy() for key in ("lower", "upper", "point", "normal")}
        for index, (_, _, _, _, first, last) in enumerate(self.geometry):
            lower, upper, point, normal = (stored[key][index] for key in ("lower", "upper", "point", "normal"))
            if not first <= 0 < last:
                continue
            axis = int(np.argmax(abs(normal)))
            distance = (points[:, axis] - point[axis]) * normal[axis] * inverse[:, axis]
            inside = np.ones(len(points), dtype=bool)
            for tangent in range(self.dimension):
                if tangent != axis:
                    halo = 2.0 / inverse[:, tangent]
                    inside &= (points[:, tangent] >= lower[tangent] - halo) & (
                        points[:, tangent] <= upper[tangent] + halo
                    )
            tolerance = np.maximum(
                1e-9,
                self.roundoff * np.maximum(1.0, np.maximum(abs(points[:, axis]), abs(point[axis])) * inverse[:, axis]),
            )
            changed = inside & ((distance > tolerance) | (abs(distance) < tolerance) | (abs(distance + 1) < tolerance))
            if np.any(changed & (original[:, axis] >= 4) & (original[:, axis] <= 7)):
                raise ValueError(
                    "A physical B-spline wall intersects a THB truncation stencil; use a wall-conforming hierarchy"
                )
        self._set_thb_types(grid_size, coordinate, levels, types)

    @ti.kernel
    def _set_thb_types(
        self, grid_size: ti.template(), coordinate: ti.template(), levels: ti.template(), types: ti.template()
    ):
        for node in range(coordinate.shape[0]):
            inverse = ti.Vector.zero(self.precision, self.dimension)
            for axis in ti.static(range(self.dimension)):
                inverse[axis] = 2.0 ** levels[node, axis] / grid_size[axis]
            wall_types = self.types(coordinate[node], inverse, ti.Vector.zero(ti.i32, self.dimension), 0)
            for axis in ti.static(range(self.dimension)):
                code = wall_types[axis]
                if code != 0:
                    mapped = 0
                    if code == 1 or code == 2:
                        mapped = code
                    elif code == 3:
                        mapped = 8
                    elif code == 4:
                        mapped = 9
                    types[node, axis] = mapped


def validate_bspline_planes(planes, grid_size, domain=None, origin=None, precision=real, periodic=()):
    """Do not silently move a physical wall to a nearby control point."""
    result = []
    origin = np.zeros(len(grid_size)) if origin is None else np.asarray(origin)
    roundoff = 8 * np.finfo(np.float64 if precision == ti.f64 else np.float32).eps
    for lower, upper, point, normal, first, last in planes:
        normal = np.asarray(normal, dtype=np.float64)
        axes = np.flatnonzero(abs(normal) > 1e-10)
        if len(axes) != 1:
            raise ValueError("B-spline physical walls currently require an axis-aligned normal")
        axis = int(axes[0])
        if axis in periodic:
            raise ValueError("A physical B-spline wall cannot be normal to a periodic axis")
        normal = normal / abs(normal[axis])
        coordinate = (point[axis] - origin[axis]) / grid_size[axis]
        if abs(coordinate - round(coordinate)) > max(1e-8, roundoff * max(1.0, abs(coordinate))):
            raise ValueError(
                "B-spline physical walls must align with the grid; a cut-wall constraint is required otherwise"
            )
        result.append((lower, upper, point, normal, first, last))
    if domain is not None:
        extent = np.asarray(domain, dtype=np.float64)
        checks = list(result)
        for axis in range(len(extent)):
            if axis in periodic:
                continue
            for sign in (-1, 1):
                point, normal = origin.copy(), np.zeros(len(extent))
                point[axis], normal[axis] = (origin[axis] if sign < 0 else origin[axis] + extent[axis]), sign
                checks.append((origin, origin + extent, point, normal, 0, 1 << 30))
        for lower in checks:
            for upper in checks:
                axis = int(np.argmax(abs(lower[3])))
                if lower[3][axis] < 0 and upper[3][axis] > 0 and max(lower[4], upper[4]) < min(lower[5], upper[5]):
                    overlap = all(
                        min(lower[1][d], upper[1][d]) > max(lower[0][d], upper[0][d])
                        for d in range(len(extent))
                        if d != axis
                    )
                    distance = upper[2][axis] - lower[2][axis]
                    tolerance = max(
                        1e-8,
                        roundoff
                        * max(1.0, abs(lower[2][axis] / grid_size[axis]), abs(upper[2][axis] / grid_size[axis])),
                    )
                    if overlap and 0 < distance / grid_size[axis] < 3 - tolerance:
                        raise ValueError(
                            "Opposing B-spline physical walls require at least three grid cells between them"
                        )
    return result
