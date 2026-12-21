# Source notices

Preserve the component licenses and copyright notices with this research handoff. The ComFree Core license is included here and alongside the core files. It specifies permitted noncommercial research and academic uses, redistribution conditions and restrictions. Read the component notices before further sharing. A distribution metadata field does not replace source-file terms.

The study's geometry revision changes how mesh IDs vary across worlds. The following files differ from the saved upstream M3 copy. Each is marked with a comment in the delivered development copy. The diff files under `provenance/patches/comfree_v1_*` show the exact edits.

- `src/vendor/comfree_warp_v1/comfree_core/_src/types.py`
- Under `src/vendor/comfree_warp_v1/mujoco_warp/_src/`, the files `bvh.py`, `collision_convex.py`, `collision_core.py`, `collision_primitive.py`, `collision_sdf.py`, `ray.py`, `render.py`, `sensor.py` and `types.py`.

The two ComFree package names correspond to separate code bases. The later implementation was carried from the pinned local environment. The original MuJoCo Warp notices, Apache license, ComFree Core Academic Research License, repository notices and hand asset licenses are retained. See [Code origins](../docs/CODE_ORIGINS.md) for the study wrappers and local adaptations.
