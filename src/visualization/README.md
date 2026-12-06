# Real-Time Scientific Visualization for Particle, Grid, and Surface Mechanics

`src/visualization` provides an interactive viewer for small GeoTaichi
simulations. It uses the vendored PyRender package together with Pyglet and
PyOpenGL and does not create a Taichi GGUI window.

## Capabilities

- Particle rendering with scalar or per-particle radii.
- Dynamic triangle meshes and wireframe surfaces.
- Adapters for DEM particles, DEM triangle walls, LSDEM surfaces, MPM
  particles, and IGA patches.
- Pause/resume, single-step, configurable steps per frame, and reset.
- Orbit/trackball camera controls, domain bounds, lights, and diagnostic text.
- Solver adapters invoked through existing `run(visualize=True)` paths.

## Geometric problem and assumptions

Rendering samples the accepted mechanical state. It introduces no mechanical
force or integration rule. Camera frames require a nonzero viewing direction
and an up hint not parallel to it; particle display radii are positive.

```math
t_n=t_0+\sum_{j=0}^{n-1}\Delta t_j \tag{VIS-1}
```

Here $`t_n`$ is displayed physical time after $`n`$ accepted steps, $`t_0`$ the initial time and $`\Delta t_j`$ accepted step lengths. The constant-step special case is $`t_n=t_0+n\Delta t`$; frame count is not physical time.

## Spatial transformations

Normalize the view direction, form a perpendicular right direction and complete
the orthonormal frame by a cross product:

```math
\boldsymbol f=\frac{\boldsymbol c-\boldsymbol e}{\|\boldsymbol c-\boldsymbol e\|} \tag{VIS-2}
```

Here $`\boldsymbol e`$ is the camera eye, $`\boldsymbol c`$ its target and $`\boldsymbol f`$ the unit forward direction.

```math
\boldsymbol r=\frac{\boldsymbol f\times\boldsymbol u_0}{\|\boldsymbol f\times\boldsymbol u_0\|} \tag{VIS-3}
```

Here $`\boldsymbol u_0`$ is the up hint and $`\boldsymbol r`$ the unit right direction. The denominator must be nonzero.

```math
\boldsymbol u=\boldsymbol r\times\boldsymbol f \tag{VIS-4}
```

Here $`\boldsymbol u`$ is the corrected unit up direction; $`\boldsymbol r`$ and $`\boldsymbol f`$ come from (VIS-2)–(VIS-3).

Putting the frame axes into the columns of a rigid transform gives the
camera-to-world pose. The negative forward column follows the camera's local
negative-z viewing convention.

```math
\boldsymbol T_{cw}=\begin{bmatrix}\boldsymbol r&\boldsymbol u&-\boldsymbol f&\boldsymbol e\\0&0&0&1\end{bmatrix} \tag{VIS-5}
```

Here $`\boldsymbol T_{cw}`$ maps homogeneous camera coordinates to world coordinates. Its inverse maps world points to camera coordinates.

At forward depth $`-z_c`$, similar triangles give vertical frustum half-height $`(-z_c)\tan(\theta/2)`$ and horizontal half-width $`a`$ times that value. Dividing camera coordinates by these bounds gives:

```math
x_{\mathrm{ndc}}=\frac{x_c}{-z_c\,a\tan(\theta/2)},\qquad z_c<0 \tag{VIS-6}
```

Here $`x_c,z_c`$ are camera-space coordinates, $`a`$ viewport width divided by height, $`\theta`$ vertical field of view and $`x_\mathrm{ndc}`$ the normalized horizontal coordinate.

```math
y_{\mathrm{ndc}}=\frac{y_c}{-z_c\tan(\theta/2)},\qquad z_c<0 \tag{VIS-7}
```

Here $`y_c,z_c`$ are camera-space coordinates and $`y_\mathrm{ndc}`$ the normalized vertical coordinate; $`\theta`$ is as in (VIS-6). Depth clipping remains a separate rendering operation.

```math
\boldsymbol T_p=\begin{bmatrix}s r_p\boldsymbol I&\boldsymbol x_p\\\boldsymbol0^T&1\end{bmatrix} \tag{VIS-8}
```

Here $`\boldsymbol x_p`$ is particle position, $`r_p`$ its physical display radius, $`s`$ a dimensionless display scale and $`\boldsymbol I`$ the three-dimensional identity. This transform places a unit-sphere instance without modifying mechanical geometry.

## Sampling and computational sequence

| Stage / operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. `_advance_model` | Consume playback step budget and call the model's physical step callback. Read its actual accepted time (VIS-1), not frame count. | Accepted solver state and time; paused frames perform no mechanical advance. |
| 2. Source `snapshot` | `_synchronize_scene` reads current particle positions/radii or mesh vertices/faces from the adapter. | Host snapshot of the accepted state. |
| 3. Camera pose | `_camera_pose` evaluates forward/right/up (VIS-2)–(VIS-4) and assembles (VIS-5). | Camera-to-world pose; the renderer inverts it for world-to-camera coordinates. Invalid viewing/up directions cannot define a valid frame. |
| 4. Instance geometry | `_particle_poses` applies (VIS-8) to a unit-sphere instance; triangle sources use their accepted vertex coordinates directly. | Instance transforms or mesh vertex buffers. Display scale/radii do not alter mechanical geometry. |
| 5. Buffer/scene synchronization | Upload updated instance poses when topology/count is compatible; otherwise replace the corresponding rendering object. | Scene for camera projection and rasterization. |
| 6. Rendering | Apply perspective scaling (VIS-6)–(VIS-7), depth clipping and rasterization through the rendering backend. | Image/frame and playback diagnostics. |

## Package layout

| Path | Responsibility |
| --- | --- |
| `sources.py` | Host-side particle and triangle render-source descriptions |
| `adapters.py` | DEM, MPM, level-set, and IGA source adapters |
| `realtime.py` | Scene model, playback controller, and options |
| `RealtimeViewer.py` | Interactive viewer |
| `solver_adapters.py` | High-level solver-to-viewer lifecycle adapters |

## Callback example

```python
import numpy as np
from src.visualization.realtime import CallbackSceneModel, RealtimeViewerOptions
from src.visualization.sources import ParticleRenderSource
from src.visualization.RealtimeViewer import RealtimeViewer

positions = np.array([[0.2, 0.3, 0.4], [0.6, 0.7, 0.4]])

source = ParticleRenderSource(
    positions=lambda: positions,
    radii=0.05,
    color=(0.22, 0.58, 0.95),
)
model = CallbackSceneModel(
    name="particles",
    render_sources=(source,),
    time_step=1.0e-3,
    step_callback=lambda: None,
    domain_min=(0.0, 0.0, 0.0),
    domain_max=(1.0, 1.0, 1.0),
)
viewer = RealtimeViewer(
    model,
    RealtimeViewerOptions(start_paused=True, steps_per_frame=4),
)
viewer.run()
```

For a configured solver, prefer its facade integration:

```python
dem.run(visualize=True)
mpm.run(visualize=True)
iga.run(visualize=True, visualize_resolution=16)
```

## Runtime boundary

Render sources create host snapshots only when a frame is synchronized. They
read existing Taichi fields through `to_numpy()` but never allocate mechanical
state or feed values back into the numerical backend. Rendering therefore
remains an explicit output boundary.

Large scenes may be expensive because particle and dynamic mesh snapshots are
copied to the host every rendered frame. Use file-based VTU output for large
production runs and reserve the real-time viewer for setup checks and small
interactive cases.

## Dependencies and tests

The viewer depends on the vendored `third_party/pyrender` assets, Pyglet, and
PyOpenGL. Headless systems need an appropriate OpenGL context or should use
file output instead. Tests are under `tests/unit/visualization/` and
`tests/integration/visualization/`.
