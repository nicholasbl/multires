# msg_tools

`msg-convert` converts AMReX plotfiles, VTK XML ImageData (`.vti`), and
single-channel image stacks into MSG archives. Formats are inferred from paths
when possible.

```sh
msg-convert plt00010 plt00010.msg
msg-convert simulation.vti simulation.msg
msg-convert --input-format image-stack 'slices/*.png' labels.msg
msg-convert --config conversion.toml
```

Configuration is split by responsibility:

- `[input]` and `[output]` identify files and optional formats.
- `[source]` selects imported variables or arrays.
- `[source.amrex]` controls AMReX-specific invalid-value handling.
- `[source.image-stack]` controls the import mode, field naming, voxel spacing, and
  explicitly discarded values.
- `[encoding.defaults]` sets the default MSG codec policy.
- `[[encoding.fields]]` transforms or overrides individual final MSG fields.

```toml
[input]
path = "simulation.vti"

[output]
path = "simulation.msg"

[source]
fields = ["density", "velocity"]

[encoding.defaults]
codec = "auto:lossless"

[[encoding.fields]]
# Multi-component VTI arrays become final fields such as velocity_x.
name = "velocity_x"
codec = "quantized:u16"
error = { relative_percent = 0.1 }
```

AMReX source fields default to `f32`; use `precision = "f64"` when required.
The invalid-value policy is either `"reject"` or `"zero"`.

```toml
[input]
path = "plt00010"
format = "amrex"

[output]
path = "plt00010.msg"

[source]
fields = [
    "temperature",
    { name = "density", precision = "f64" },
]

[source.amrex]
invalid_values = "reject"

[[encoding.fields]]
name = "density"
normalize = { min = 0.0, max = 1.0 }
codec = "auto:smallest"
error = { absolute = 0.0, relative_percent = 0.01 }
```

Normalization maps and clamps a final field with
`(value - min) / (max - min)`. Stored values are in `[0, 1]`, while the
original finite, strictly increasing bounds remain in archive metadata. Codec
error tolerances remain expressed in the original physical units.

Image stacks must contain consistently sized L8 or L16 images. The default
`mode = "label"` creates a `LabelU8` or `LabelU16` field named `labels`.
Use `mode = "intensity"` to import raw pixel values into a continuous `f32`
field named `intensity`. Both modes use voxel-center positions and let you
override the field name with `field`. Every pixel, including zero, is present
unless its raw value appears in `discard`. Discarding happens before any
configured normalization. File names matching the input pattern are ordered by
their numeric component.

```toml
[input]
path = "slices/segmentation-*.png"
format = "image-stack"

[output]
path = "segmentation.msg"

[source.image-stack]
field = "segmentation"
spacing = [0.7, 0.7, 1.25]
discard = []
```

Command-line input and output paths may override both configured paths as a
pair. `--field` and `--amrex-replace-invalid` are available only without
`--config`.

## Examples

Annotated configurations are available in [`examples/`](examples):

- [`amrex.toml`](examples/amrex.toml) covers source precision, invalid values,
  normalization, and a per-field codec override.
- [`vti.toml`](examples/vti.toml) covers array selection, vector components,
  normalization, and error budgets.
- [`image-stack.toml`](examples/image-stack.toml) covers labelled image-stack
  spacing and explicit discard values.
- [`image-stack-intensity.toml`](examples/image-stack-intensity.toml) imports
  a continuous `f32` field and allows compact encodings that preserve its
  intensities exactly.
- [`codecs.toml`](examples/codecs.toml) lists every codec and its requirements.

Run one after replacing its sample paths and field names:

```sh
msg-convert --config examples/amrex.toml
```

## Archive probe

`msg-probe` validates an MSG archive and reports geometry, level layout,
normalization and error metadata, decoded value ranges and sample counts,
per-codec chunk counts and storage, block-level storage, and dense-size ratios.

```sh
msg-probe simulation.msg
```

For a fast report that validates metadata and blocks without decoding scalar
chunks:

```sh
msg-probe --metadata-only simulation.msg
```

List the distinct stored label IDs across all levels. Add `--field` to print
only IDs for the named field, one per line. The list includes zero if zero is
stored as a label and skips missing voxels.

```sh
msg-probe segmentation.msg --labels
msg-probe segmentation.msg --labels --field labels
```

## Archive processing

`msg-transcode` rewrites an archive using new default or per-field codec
policies. `msg-isosurface` extracts an MC33 surface from a mapped archive into
Wavefront OBJ (`.obj`), glTF 2.0 (`.gltf`), or binary glTF (`.glb`).
`msg-label-surface` encloses the union of selected exact labels
with voxel faces and applies bounded Taubin smoothing by default. Label
selection and mesh construction run in parallel across voxel chunks, then the
tool joins shared vertices across chunk boundaries.

```sh
msg-transcode input.msg output.msg
msg-isosurface simulation.msg density 0.5 density.gltf
msg-isosurface simulation.msg density 0.5 density.glb
msg-label-surface segmentation.msg segmentation surface.obj --label 1 --label 2
msg-label-surface segmentation.msg segmentation surface.gltf --label 1 --label 2
```

`msg-label-surface` supports OBJ, glTF, and GLB. For `.gltf` label surfaces
above 5 million triangles, the top-level manifest opens all parts as separate
objects. A sibling directory holds the binary buffers and separate
`part-XXXXX.gltf` manifests that let you open just the parts you need in
Blender. Keep that directory beside the top-level manifest. Adjust the part
size with `--gltf-part-triangles`. All geometry is still extracted and, by
default, smoothed before export. Split boundaries duplicate vertices at the
same positions.

Use `.gltf` for large meshes and keep the generated `.bin` sidecar next to the
manifest when the surface fits in one part. Each export gets its own sidecar
or parts directory. If you overwrite a `.gltf`, you can delete the previous
sidecar or directory once nothing uses it.
Use `.glb` for a single file under 4 GiB. Binary geometry takes 12 bytes per
vertex, 12 bytes per triangle, and another 8 bytes per vertex with `--sample`.
Export writes bounded blocks from the extracted mesh, which still resides in RAM.

glTF export converts to Y-up so Blender's default import in a scene with unit
scale 1 restores the original MSG XYZ coordinates. `--sample` values import as
the mesh's first UV layer. Blender can handle shading and material assignment
after import.
