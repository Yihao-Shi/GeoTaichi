"""CPU preview of every stored point with depth-tested translucent front soil."""

import csv
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import time
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial.transform import Rotation
import trimesh

job, run, obj = map(Path, sys.argv[1:4])
config = json.loads((run / "run-config.json").read_text())
pile = trimesh.load_mesh(obj, merge_tex=True, merge_norm=True)
lib = ct.CDLL(str(job / "raster.so"))
ptr = ct.c_void_p
lib.project.argtypes = [ptr, ct.c_long, ptr, ct.c_double, ct.c_int, ct.c_int, ptr, ptr, ptr, ptr]
lib.project.restype = ct.c_long
lib.raster_mesh.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ct.c_int, ptr, ptr, ptr]
lib.raster_mesh.restype = None
# A point in the front half contributes to the full image only.
probe = np.zeros((1, 14), dtype=np.float64)
probe[0, 13] = 0.035
transform = np.zeros((3, 4), dtype=np.float64)
full, section = (np.full(1, -np.inf, dtype=np.float32) for _ in range(2))
full_strain, section_strain = (np.zeros(1, dtype=np.float32) for _ in range(2))
assert (
    lib.project(
        probe.ctypes.data,
        1,
        transform.ctypes.data,
        1.0,
        1,
        1,
        full.ctypes.data,
        section.ctypes.data,
        full_strain.ctypes.data,
        section_strain.ctypes.data,
    )
    == 1
)
assert full[0] == 0 and np.isneginf(section[0]) and np.isclose(full_strain[0], 0.035)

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
grid_origin = np.array(config["origin_m"])
transform = np.ascontiguousarray(np.column_stack([projection, projection @ grid_origin + shift]))
background = np.empty((height, width, 3), np.uint8)
background[:] = np.linspace([227, 231, 232], [199, 211, 216], height)[:, None, :]
texture = np.random.default_rng(94).normal(0, 0.022, (height, width)).astype(np.float32)
font_dir = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    return ImageFont.truetype(str(font_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


# Fixed log-spaced strain scale so a given color has the same meaning in every frame.
palette = np.array([[207, 211, 218], [81, 132, 169], [16, 168, 160], [243, 176, 62], [194, 45, 39]])
strain_ticks = np.array([0.0, 0.001, 0.01, 0.1, 1.0])
color_ticks = np.log10(1.0 + strain_ticks * 1000.0)


def color_at(strain):
    coordinate = np.log10(1.0 + np.maximum(strain, 0.0) * 1000.0)
    return np.column_stack([np.interp(coordinate, color_ticks, palette[:, channel]) for channel in range(3)])


def render_layer(depth, strain, triangles, steel):
    # Fill isolated projected pixel holes while retaining the closest samples.
    closest = maximum_filter(depth, size=3)
    missing = ~np.isfinite(depth) & np.isfinite(closest)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            neighbor_depth = np.roll(depth, (dy, dx), axis=(0, 1))
            copy = missing & (neighbor_depth == closest)
            strain[copy] = np.roll(strain, (dy, dx), axis=(0, 1))[copy]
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
        colors = color_at(strain[mask])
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


def render_checkpoint(archive, step):
    with (run / "progress.csv").open() as stream:
        row = next(row for row in csv.DictReader(stream) if round(float(row["time_s"]) / config["dt_s"]) == step)
    full = np.full((height, width), -np.inf, "f")
    section = full.copy()
    full_strain = np.zeros_like(full)
    section_strain = np.zeros_like(section)
    total = in_view = 0
    peak_strain = 0.0
    for first in range(0, config["particles"], 1_000_000):
        state = archive[f"state_{first}"]
        assert state.dtype == np.float64 and state.shape == (min(1_000_000, config["particles"] - first), 14)
        assert np.isfinite(state[:, [0, 1, 2, 13]]).all(), (step, first)
        peak_strain = max(peak_strain, float(state[:, 13].max()))
        in_view += lib.project(
            state.ctypes.data,
            len(state),
            transform.ctypes.data,
            -grid_origin[1],
            width,
            height,
            full.ctypes.data,
            section.ctypes.data,
            full_strain.ctypes.data,
            section_strain.ctypes.data,
        )
        total += len(state)
    assert total == config["particles"] and in_view == total, (step, total, in_view)
    advance, turns = float(row["advance_m"]), float(row["turns"])
    rot = tilt * Rotation.from_rotvec([0, 0, -2 * np.pi * turns])
    pos = rot.apply(pile.vertices) + start - advance * axis
    triangles = np.ascontiguousarray((pos @ projection.T + shift)[pile.faces])
    normal = rot.apply(pile.face_normals)
    lamp = np.array([-0.35, -0.52, 0.78])
    lighting = 0.52 + 0.53 * np.maximum(normal @ lamp, 0) + 0.20 * np.maximum(normal @ look, 0)
    steel = np.clip(lighting[:, None] * [93, 139, 176], 0, 255).astype("u1")
    a = render_layer(section, section_strain, triangles, steel)
    b = render_layer(full, full_strain, triangles, steel)
    image = Image.blend(Image.fromarray(a), Image.fromarray(b), 0.22)
    draw = ImageDraw.Draw(image)
    ink = (29, 43, 54)
    draw.text((83, 58), "Screw pile | Plastic strain", font=font(60, True), fill=ink)
    draw.text(
        (86, 141),
        f'{step * config["dt_s"]:.2f} s   |   Advance {advance:.2f} m   |   Force {float(row["pile_force_n"])/1e3:.1f} kN',
        font=font(33),
        fill=ink,
    )
    draw.text((86, 196), f"{total:,} soil particles", font=font(29), fill=ink)
    draw.text((86, 1735), "Accumulated equivalent plastic strain", font=font(26), fill=ink)
    bar = np.expm1(np.linspace(0.0, color_ticks[-1], 600) * np.log(10.0)) / 1000.0
    for i, color in enumerate(color_at(bar).astype("u1")):
        draw.line((86 + i, 1780, 86 + i, 1805), fill=tuple(color))
    for position, label in zip(color_ticks, ("0", "0.1%", "1%", "10%", "100%+")):
        x = 86 + int(599 * position / color_ticks[-1])
        draw.text((x, 1815), label, font=font(25), fill=ink, anchor="mt")
    draw.text((1265, 1780), "Front soil at 22% opacity", font=font(27), fill=ink)
    target = job / f"{step:06d}.png"
    image.save(target.with_suffix(".partial"), format="PNG")
    os.replace(target.with_suffix(".partial"), target)
    print(f"Rendered {target.name}, projected {total:,} points, peak strain {peak_strain:.6g}", flush=True)


def publish_movie():
    frames = sorted(job.glob("[0-9][0-9][0-9][0-9][0-9][0-9].png"))
    if len(frames) < 2:
        return
    partial = job / "preview.partial.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-filter_threads",
            "2",
            "-framerate",
            "2",
            "-pattern_type",
            "glob",
            "-i",
            str(job / "[0-9][0-9][0-9][0-9][0-9][0-9].png"),
            "-vf",
            "fps=30,tpad=stop_mode=clone:stop_duration=1",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial),
        ],
        check=True,
    )
    os.replace(partial, job / "screw-pile-h200-plastic-strain.mp4")
    print(f"Published {len(frames)} checkpoint frames, {frames[0].stem} to {frames[-1].stem}", flush=True)


latest = run / "latest.npz"
last_step = -1
while True:
    # Open the published checkpoint once. The descriptor stays valid if the solver replaces its name.
    with latest.open("rb") as handle, np.load(handle, allow_pickle=False) as archive:
        step = int(archive["step"])
        if step > last_step:
            if not (job / f"{step:06d}.png").is_file():
                render_checkpoint(archive, step)
            last_step = step
            publish_movie()
    if step * config["dt_s"] >= config["stop_time_s"] or (run.parent / (run.name + ".exit")).is_file():
        break
    time.sleep(10.0)
