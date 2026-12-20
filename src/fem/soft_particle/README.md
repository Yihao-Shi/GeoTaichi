# Deformable Soft-Particle Contact in Finite Element–Discrete Element Mechanics

This package extracts the boundary of a TET4/HEX8 deformable FEM body and
assembles surface contact without changing the body’s bulk discretization.

## Mathematical problem and assumptions

The bulk follows the [FEM momentum and material equations](../README.md#fem-theory-log).
The boundary has consistently oriented, nondegenerate triangles. Contact is
unilateral and uses the shared [interface laws](../../physics_model/contact_model/README.md).
A soft body’s mass and internal history remain deformable FEM state.

## Spatial contact discretization

```math
\boldsymbol f_i^c=w_i\boldsymbol F_c \tag{SOFT-1}
```

Here $`i`$ labels a point–triangle/edge–edge stencil vertex, $`w_i`$ its signed closest-feature weight and $`\boldsymbol F_c`$ local contact force. The weights sum to zero, so total internal contact force vanishes. Using the same weights in relative velocity preserves contact power.

The gap, contact measure, effective mass and law evaluation are derived in the
[FEDEM soft-particle stencil](../../fedem/README.md#explicit-deformable--deformable-stencil).
The measure converts traction stiffness into a force stiffness; omitting it
changes contact response under boundary refinement.

## Time integration and computational sequence

| Stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Geometry/history preparation | Current FEM boundary positions update oriented pseudonormals. If displacement/interval requires a search rebuild, save old keyed history, rebuild PT/EE candidates, then recover surviving history. | Current finite-feature candidates, area weights and persistent tangential overlap. |
| 2. Point–triangle force | `resolve_point_triangle_contact` evaluates signed geometry, relative velocity and effective mass from (SP-1)–(SP-4), (SP-D1) in the FEDEM derivation, with the directed nodal area measure (SP-5). | Local normal/tangential law force and trial history. The two directed PT passes use their stated half measures. |
| 3. Edge–edge force | `resolve_edge_edge_contact` evaluates finite-segment closest points and unsigned separation. A positive contact thickness supplies pre-crossing activation. | Local EE force/history using the same selected law and its own geometric measure. |
| 4. Force scatter | Apply signed stencil weights (SOFT-1), equivalently (SP-6), to `state.external_force`; use those same weights for relative velocity. | Nodal contact load with the stated zero-resultant/work identity; bulk internal force is still assembled by FEM. |
| 5. FEM motion and diagnostics | The owning explicit step adds this load to its bulk force, applies its mass/velocity/position updates under bulk/contact stability, then evaluates endpoint geometry. | New FEM state. Call `resolve` with `advance_history=False` for diagnostic-only contact reevaluation; it must not advance tangential history again. |

An implicit IPC consumer assembles energy derivatives at each Newton trial and enforces swept clearance. The owning solver accepts or restores state.

Setup and supported coupling branches are maintained in the
[FEDEM documentation](../../fedem/README.md#soft-particle-contact).
