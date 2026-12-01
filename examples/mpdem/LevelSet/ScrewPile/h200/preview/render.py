"""CPU preview of every stored point with depth-tested translucent front soil."""

import csv
import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial.transform import Rotation
import trimesh

job, run = map(Path, sys.argv[1:3])
snapshots = sys.argv[3:]
config = json.loads((run / "run-config.json").read_text())
with (run / "progress.csv").open() as stream:
    rows = {round(float(row["time_s"]) / config["dt_s"]): row for row in csv.DictReader(stream) if row.get("elapsed_s")}
rows[0] = dict(advance_m=0, turns=0, pile_force_n=0)
# The prescribed pose uses the original, tip-based coordinate system.
inputs = run.parent / "source/examples/mpdem/LevelSet/screw_pile/inputs"
mesh_name = json.loads((inputs / "pile.json").read_text())["mesh"]
pile = trimesh.load_mesh(inputs / mesh_name, merge_tex=True, merge_norm=True)
assert np.isclose(pile.bounds[0, 2], 0.0) and np.isclose(pile.extents[2], config["geometry"]["length_m"])
lib = ct.CDLL(str(job / "raster.so"))
ptr = ct.c_void_p
lib.project.argtypes = [ptr, ct.c_long, ptr, ct.c_uint16, ct.c_int, ct.c_int, ptr, ptr, ptr, ptr]
lib.project.restype = ct.c_long
lib.raster_mesh.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ct.c_int, ptr, ptr, ptr]
lib.raster_mesh.restype = None
assert lib.project(*(np.zeros(3, dtype=np.uint16).ctypes.data, 0, 0, 0, 0, 0, 0, 0, 0, 0)) == 0

width, height = 1760, 1920
pixel_scale = 50.0
look = np.array([0.31, -0.90, 0.32])
look /= np.linalg.norm(look)
right = np.cross([0, 0, 1], look)
right /= np.linalg.norm(right)
up = np.cross(look, right)
projection = np.array([pixel_scale * right, -pixel_scale * up, look])
focus = np.array([0.0, 0.0, 14.0])
shift = np.array([width / 2, height / 2 + 15, 0.0]) - projection @ focus
tilt = Rotation.from_quat(config["tilt"])
axis = tilt.apply([0, 0, 1])
start = np.array(config["start_tip_m"])
soil_height = config["soil_size_m"][2]
background = np.empty((height, width, 3), np.uint8)
background[:] = np.linspace([227, 231, 232], [199, 211, 216], height)[:, None, :]
texture = np.random.default_rng(94).normal(0, 0.022, (height, width)).astype(np.float32)
font_dir = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    if font_dir.is_dir():
        name = font_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    else:
        name = Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if bold else "Arial.ttf")
    return ImageFont.truetype(str(name), size)


palette = np.array([[105, 69, 37], [174, 122, 69], [225, 183, 121]])


def render_layer(depth, raw_height, origin, scale, triangles, steel):
    # Fill isolated projected pixel holes while retaining the closest samples.
    closest = maximum_filter(depth, size=3)
    missing = ~np.isfinite(depth) & np.isfinite(closest)
    raw_height[missing] = maximum_filter(raw_height, size=3)[missing]
    depth[missing] = closest[missing]
    mask = np.isfinite(depth)
    rgb = background.copy()
    if mask.any():
        # Reconstruct a screen-space normal for diffuse sand shading.
        finite_depth = np.where(mask, depth, 0.0)
        smoothed = gaussian_filter(finite_depth, 1.2) / np.maximum(gaussian_filter(mask.astype("f"), 1.2), 1e-5)
        dy, dx = np.gradient(smoothed * pixel_scale)
        norm = np.sqrt(1.0 + dx**2 + dy**2)
        shade = np.clip(0.83 + 0.38 * (1 + 0.47 * dx + 0.50 * dy) / norm + texture, 0.68, 1.23)
        z = (raw_height[mask] * scale[2] + origin[2]) / soil_height
        colors = np.column_stack([np.interp(z, [0.0, 0.5, 1.0], palette[:, c]) for c in range(3)])
        rgb[mask] = np.clip(colors * shade[mask, None], 0, 255).astype("u1")
    mesh_depth = np.full((height, width), -np.inf, "f")
    lib.raster_mesh(
        triangles.ctypes.data,
        steel.ctypes.data,
        len(triangles),
        width,
        height,
        depth.ctypes.data,
        mesh_depth.ctypes.data,
        rgb.ctypes.data,
    )
    return rgb


for index, name in enumerate(snapshots):
    step = int(Path(name).stem)
    row = rows[step]
    full = np.full((height, width), -np.inf, "f")
    section = full.copy()
    full_height = np.zeros_like(full)
    section_height = np.zeros_like(section)
    total = in_view = 0
    with np.load(run / "snapshots" / name, allow_pickle=False) as archive:
        origin, scale = archive["origin"], archive["scale"]
        transform = np.ascontiguousarray(np.column_stack([projection * scale, projection @ origin + shift]))
        split_y = int(np.ceil(-origin[1] / scale[1]))
        for first in range(0, config["particles"], 1_000_000):
            points = archive[f"position_{first}"]
            assert points.dtype == np.uint16 and points.shape == (min(1_000_000, config["particles"] - first), 3), name
            points = np.ascontiguousarray(points)
            in_view += lib.project(
                points.ctypes.data,
                len(points),
                transform.ctypes.data,
                split_y,
                width,
                height,
                full.ctypes.data,
                section.ctypes.data,
                full_height.ctypes.data,
                section_height.ctypes.data,
            )
            total += len(points)
    assert total == config["particles"] and in_view == total, (name, total, in_view)
    advance, turns = float(row["advance_m"]), float(row["turns"])
    rot = tilt * Rotation.from_rotvec([0, 0, -2 * np.pi * turns])
    pos = rot.apply(pile.vertices) + start - advance * axis
    triangles = np.ascontiguousarray((np.einsum("ij,kj->ik", pos, projection) + shift)[pile.faces])
    assert np.isfinite(triangles).all()
    normal = rot.apply(pile.face_normals)
    lamp = np.array([-0.35, -0.52, 0.78])
    lighting = 0.52 + 0.53 * np.maximum(np.einsum("ij,j->i", normal, lamp), 0)
    lighting += 0.20 * np.maximum(np.einsum("ij,j->i", normal, look), 0)
    steel = np.clip(lighting[:, None] * [93, 139, 176], 0, 255).astype("u1")
    a = render_layer(section, section_height, origin, scale, triangles, steel)
    b = render_layer(full, full_height, origin, scale, triangles, steel)
    image = Image.blend(Image.fromarray(a), Image.fromarray(b), 0.22)
    draw = ImageDraw.Draw(image)
    ink = (29, 43, 54)
    draw.text((83, 58), "Screw pile installation", font=font(60, True), fill=ink)
    draw.text(
        (86, 141),
        f'{step * config["dt_s"]:.1f} s   |   Advance {advance:.2f} m   |   Force {float(row["pile_force_n"])/1e3:.1f} kN',
        font=font(33),
        fill=ink,
    )
    draw.text((86, 196), f"{total:,} soil particles", font=font(29), fill=ink)
    draw.text((86, 1735), "Depth below initial surface (m)", font=font(26), fill=ink)
    for i in range(480):
        value = 1 - i / 479
        color = tuple(int(np.interp(value, [0.0, 0.5, 1.0], palette[:, c])) for c in range(3))
        draw.line((86 + i, 1780, 86 + i, 1805), fill=color)
    for x, value in [(86, 0), (318, soil_height / 2), (544, soil_height)]:
        draw.text((x, 1815), f"{value:g}", font=font(25), fill=ink)
    draw.text((1265, 1780), "Front soil at 22% opacity", font=font(27), fill=ink)
    target = job / f"{index:04d}.png"
    image.save(target.with_suffix(".partial"), format="PNG")
    os.replace(target.with_suffix(".partial"), target)
    print(f"Rendered {target.name}, step {step}, projected {total:,} points", flush=True)
