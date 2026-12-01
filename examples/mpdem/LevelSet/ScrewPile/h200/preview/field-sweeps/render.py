"""Render a spatial section sweep from the one H200 checkpoint containing fields.

Run from the GeoTaichi root with its Python environment. Compile raster.cpp into
raster.so beside this script, then pass an empty temporary directory for frames.
"""

import csv
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial.transform import Rotation
import taichi as ti
import trimesh

from src.mpm.PostPlot import SmoothVar

job = Path(__file__).resolve().parent
run = job.parents[1] / "results"
work = Path(sys.argv[1])
config = json.loads((run / "run-config.json").read_text())
origin = np.array(config["origin_m"])
num_particles = config["particles"]
width, height = 1760, 1920
cuts = np.linspace(-3.5, 3.5, 36)
cut_interval = cuts[1] - cuts[0]
smooth_dx = 2 * config["grid_size_m"]
# Two particle stencils can overlap only when their separation is below 3 dx.
halo = 3 * smooth_dx
look = np.array([0.31, -0.90, 0.32])
look /= np.linalg.norm(look)
right = np.cross([0, 0, 1], look)
right /= np.linalg.norm(right)
up = np.cross(look, right)
pixel_scale = 50.0
projection = np.array([pixel_scale * right, -pixel_scale * up, look])
shift = np.array([width / 2, height / 2 + 15, 0.0]) - projection @ [0.0, 0.0, 14.0]
transform = np.ascontiguousarray(np.column_stack([projection, projection @ origin + shift]))
lib = ct.CDLL(str(job / "raster.so"))
ptr = ct.c_void_p
lib.project_bands.argtypes = [
    ptr,
    ptr,
    ptr,
    ct.c_long,
    ptr,
    ct.c_double,
    ct.c_double,
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ptr,
    ptr,
    ptr,
]
lib.project_bands.restype = ct.c_long
lib.raster_mesh.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ct.c_int, ptr, ptr, ptr]
lib.raster_mesh.restype = None


def active_bands(files, band):
    return [file for file in files[max(0, band - 1) : band + 2] if file.stat().st_size]


def raster_checkpoint():
    # Shard by x so SmoothVar can reuse one bounded allocation with an exact halo.
    files = [work / f"soil-{band}.bin" for band in range(8)]
    assert not any(file.exists() for file in files)
    x_min = -8.0 - origin[0]
    tile_width = 2.0
    lower = np.full(3, np.inf)
    upper = -lower
    with np.load(run / "latest.npz", allow_pickle=False) as archive:
        step = int(archive["step"].item())
        total = 0
        for start in range(0, num_particles, 1_000_000):
            state = archive[f"state_{start}"]
            count = min(num_particles - start, 1_000_000)
            assert state.dtype == np.float64 and state.shape == (count, 14)
            data = np.ascontiguousarray(state[:, [0, 1, 2, 8, 13]], dtype=np.float32)
            assert np.isfinite(data).all()
            lower = np.minimum(lower, data[:, :3].min(axis=0))
            upper = np.maximum(upper, data[:, :3].max(axis=0))
            bands = np.clip(np.floor((data[:, 0] - x_min) / tile_width).astype(int), 0, len(files) - 1)
            for band in np.unique(bands):
                with files[band].open("ab") as stream:
                    data[bands == band].tofile(stream)
            total += count
        assert total == num_particles
    print(f"Read {total:,} particles at step {step}", flush=True)
    for file in files:
        file.touch(exist_ok=True)
    capacity = max(sum(file.stat().st_size // 20 for file in active_bands(files, band)) for band in range(len(files)))
    ti.init(arch=ti.cpu, cpu_max_num_threads=8, default_fp=ti.f32)
    smoother = SmoothVar(
        dict(smooth_rad=smooth_dx, lower_bound=lower - 3 * smooth_dx, upper_bound=upper + 3 * smooth_dx), capacity
    )
    position = np.empty((capacity, 3), dtype=np.float32)
    weight = np.zeros(capacity, dtype=np.float32)
    stress = np.empty(capacity, dtype=np.float32)
    depth = np.full((len(cuts) + 1, height, width), -np.inf, dtype=np.float32)
    strain_image = np.zeros_like(depth)
    stress_image = np.zeros_like(depth)
    total = 0
    for band in range(len(files)):
        left = -np.inf if band == 0 else x_min + tile_width * band
        right_edge = np.inf if band == len(files) - 1 else x_min + tile_width * (band + 1)
        selected = []
        for file in active_bands(files, band):
            data = np.memmap(file, mode="r", dtype=np.float32).reshape(-1, 5)
            selected.append(data[(data[:, 0] >= left - halo) & (data[:, 0] < right_edge + halo)])
        data = np.concatenate(selected)
        count = len(data)
        position[:count] = data[:, :3]
        position[count:] = position[0]
        # Seeded soil has constant particle mass. Unit mass cancels on the normalized grid.
        weight[:count] = 1.0
        weight[count:] = 0.0
        stress[:count] = data[:, 3]
        stress[count:] = 0.0
        smooth = smoother.run(position, weight, stress)
        core = (data[:, 0] >= left) & (data[:, 0] < right_edge)
        points = np.ascontiguousarray(data[core, :3])
        plastic = np.ascontiguousarray(data[core, 4])
        vertical = np.ascontiguousarray(-smooth[:count][core] * 0.001)  # compression-positive kPa
        assert np.isfinite(vertical).all()
        visible = lib.project_bands(
            points.ctypes.data,
            plastic.ctypes.data,
            vertical.ctypes.data,
            len(points),
            transform.ctypes.data,
            cuts[0] - origin[1],
            cut_interval,
            len(cuts),
            width,
            height,
            depth.ctypes.data,
            strain_image.ctypes.data,
            stress_image.ctypes.data,
        )
        assert visible == len(points)
        total += visible
        print(f"Projected {total:,}/{num_particles:,} particles", flush=True)
    assert total == num_particles
    return step, depth, strain_image, stress_image


font_path = Path("/System/Library/Fonts/Supplemental")
palette = np.array([[225, 229, 235], [84, 147, 189], [33, 164, 150], [246, 180, 65], [183, 45, 43]])
background = np.empty((height, width, 3), np.uint8)
background[:] = np.linspace([238, 241, 243], [200, 211, 218], height)[:, None, :]


def colors(values):
    return np.column_stack([np.interp(values, np.linspace(0.0, 1.0, len(palette)), channel) for channel in palette.T])


def render_layer(depth, values, triangles, steel):
    closest = maximum_filter(depth, size=3)
    missing = ~np.isfinite(depth) & np.isfinite(closest)
    values = values.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            copy = missing & (np.roll(depth, (dy, dx), axis=(0, 1)) == closest)
            values[copy] = np.roll(values, (dy, dx), axis=(0, 1))[copy]
    mask = np.isfinite(closest)
    rgb = background.copy()
    smooth_depth = gaussian_filter(np.where(mask, closest, 0.0), 1.2)
    coverage = gaussian_filter(mask.astype(np.float32), 1.2)
    dy, dx = np.gradient(pixel_scale * smooth_depth / np.maximum(coverage, 1e-5))
    shade = np.clip(0.83 + 0.38 * (1 + 0.47 * dx + 0.50 * dy) / np.sqrt(1.0 + dx * dx + dy * dy), 0.68, 1.23)
    rgb[mask] = np.clip(colors(values[mask]) * shade[mask, None], 0, 255).astype(np.uint8)
    mesh_depth = np.full_like(depth, -np.inf)
    lib.raster_mesh(
        triangles.ctypes.data,
        steel.ctypes.data,
        len(triangles),
        width,
        height,
        closest.ctypes.data,
        mesh_depth.ctypes.data,
        rgb.ctypes.data,
    )
    return Image.fromarray(rgb)


def render_sweeps(step, depth, strain, stress):
    time = step * config["dt_s"]
    with (run / "progress.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if round(float(r["time_s"]) / config["dt_s"]) == step)
    # Prescribed poses are defined in the input mesh's tip-based coordinates.
    inputs = run.parent / "source/examples/mpdem/LevelSet/screw_pile/inputs"
    mesh_name = json.loads((inputs / "pile.json").read_text())["mesh"]
    pile = trimesh.load_mesh(inputs / mesh_name, merge_tex=True, merge_norm=True)
    assert np.isclose(pile.bounds[0, 2], 0.0) and np.isclose(pile.extents[2], config["geometry"]["length_m"])
    tilt = Rotation.from_quat(config["tilt"])
    rot = tilt * Rotation.from_rotvec([0, 0, -2 * np.pi * float(row["turns"])])
    pos = rot.apply(pile.vertices) + config["start_tip_m"] - float(row["advance_m"]) * tilt.apply([0, 0, 1])
    triangles = np.ascontiguousarray((np.einsum("ij,kj->ik", pos, projection) + shift)[pile.faces])
    normals = rot.apply(pile.face_normals)
    lamp = np.einsum("ij,j->i", normals, [-0.35, -0.52, 0.78])
    camera = np.einsum("ij,j->i", normals, look)
    lighting = 0.52 + 0.53 * np.maximum(lamp, 0) + 0.20 * np.maximum(camera, 0)
    assert np.isfinite(triangles).all() and np.isfinite(lighting).all()
    steel = np.clip(lighting[:, None] * [93, 139, 176], 0, 255).astype(np.uint8)
    title_font = ImageFont.truetype(str(font_path / "Arial Bold.ttf"), 60)
    text_font = ImageFont.truetype(str(font_path / "Arial.ttf"), 31)
    ink = (29, 43, 54)
    bar = colors(np.linspace(0.0, 1.0, 680)).astype(np.uint8)

    # Prefix from the back of the specimen. Plane n then contains all bands behind cut n-1.
    for band in range(len(cuts) - 1, -1, -1):
        behind = depth[band + 1] > depth[band]
        for field in (depth, strain, stress):
            field[band][behind] = field[band + 1][behind]

    for name, title, label, values, ticks in (
        (
            "plastic-strain",
            "Equivalent plastic strain",
            "Accumulated plastic strain",
            strain,
            [(0.0, "0"), (0.1003, "0.1%"), (0.3471, "1%"), (0.668, "10%"), (1.0, "100%+")],
        ),
        (
            "vertical-stress",
            "Vertical stress",
            "Vertical compression (kPa) | B-spline smoothed",
            stress,
            [(0.0, "0"), (0.25, "75"), (0.5, "150"), (0.75, "225"), (1.0, "300+")],
        ),
    ):
        frame_dir = work / name
        frame_dir.mkdir()

        def normalize(field):
            if name == "plastic-strain":
                return np.log1p(np.maximum(field, 0.0) * 1000) / np.log(1001.0)
            return field / 300.0

        full = render_layer(depth[0], normalize(values[0]), triangles, steel)
        # Start at the far side so the section moves toward the camera.
        for index, cut_index in enumerate(range(len(cuts) - 1, -1, -1)):
            cut = cuts[cut_index]
            section = render_layer(depth[cut_index + 1], normalize(values[cut_index + 1]), triangles, steel)
            image = Image.blend(section, full, 0.22)
            draw = ImageDraw.Draw(image)
            draw.text((83, 58), f"Screw pile | {title}", font=title_font, fill=ink)
            draw.text(
                (86, 141), f"Snapshot at {time:.2f} s   |   Moving section y = {cut:+.2f} m", font=text_font, fill=ink
            )
            draw.text(
                (86, 196), f"{num_particles:,} soil particles   |   Front soil at 22% opacity", font=text_font, fill=ink
            )
            draw.text((86, 1735), label, font=text_font, fill=ink)
            for pixel, color in enumerate(bar):
                draw.line((86 + pixel, 1780, 86 + pixel, 1810), fill=tuple(color))
            for fraction, tick in ticks:
                draw.text((86 + round(679 * fraction), 1820), tick, font=text_font, fill=ink, anchor="mt")
            image.save(frame_dir / f"{index:04d}.png", compress_level=2)
        print(f"Rendered {len(cuts)} {name} sections at t={time:.2f} s", flush=True)


render_sweeps(*raster_checkpoint())
