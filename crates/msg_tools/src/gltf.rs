use std::{
    collections::{HashMap, hash_map::Entry},
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use multires::Mesh3D;
use serde_json::{Value, json};
use tempfile::NamedTempFile;

pub enum Container {
    External,
    Binary,
}

pub fn write(
    path: &Path,
    mesh: &Mesh3D,
    write_uvs: bool,
    container: Container,
    generator: &str,
) -> Result<()> {
    let mut document = scene(generator);
    let parent = output_directory(path);
    if mesh.indices.is_empty() {
        return match container {
            Container::External => write_file(path, parent, |out| write_json(out, &document)),
            Container::Binary => write_glb(path, parent, &document, 0, |_| Ok(())),
        };
    }

    let layout = MeshLayout::new(mesh, write_uvs)?;
    let byte_length = layout.byte_length();
    match container {
        Container::External => {
            // Give each export its own buffer so a failed or concurrent write
            // cannot invalidate a manifest that already references a buffer.
            let mut buffer = tempfile::Builder::new()
                .prefix(&format!("{generator}-"))
                .rand_bytes(12)
                .suffix(".bin")
                .tempfile_in(parent)
                .with_context(|| format!("creating binary buffer for {}", path.display()))?;
            let bin = buffer.path().to_path_buf();
            let name = generated_name(&bin)?;
            layout.add_to_scene(&mut document, Some(name), None);
            write_buffered(buffer.as_file_mut(), &bin, |out| {
                write_mesh(out, mesh, write_uvs)
            })?;
            write_file(path, parent, |out| write_json(out, &document))?;
            buffer.disable_cleanup(true);
            eprintln!(
                "wrote geometry buffer {} ({byte_length} bytes)",
                bin.display()
            );
            Ok(())
        }
        Container::Binary => {
            layout.add_to_scene(&mut document, None, None);
            write_glb(path, parent, &document, byte_length, |out| {
                write_mesh(out, mesh, write_uvs)
            })
        }
    }
}

/// Split a label surface into Blender objects with individually importable manifests.
pub fn write_label_parts(path: &Path, mesh: &Mesh3D, triangles_per_part: usize) -> Result<()> {
    const GENERATOR: &str = "msg-label-surface";
    ensure!(
        (1..=i32::MAX as usize / 3).contains(&triangles_per_part),
        "triangles per part must be between 1 and {}",
        i32::MAX / 3
    );
    if mesh.indices.len() <= triangles_per_part {
        return write(path, mesh, false, Container::External, GENERATOR);
    }

    let parent = output_directory(path);
    let mut directory = tempfile::Builder::new()
        .prefix("msg-label-surface-parts-")
        .rand_bytes(12)
        .tempdir_in(parent)
        .with_context(|| format!("creating parts directory for {}", path.display()))?;
    let folder = generated_name(directory.path())?;
    let mut combined = scene(GENERATOR);
    let mut part = Mesh3D::default();
    let mut local_ids = HashMap::new();

    for (part_index, triangles) in mesh.indices.chunks(triangles_per_part).enumerate() {
        part.positions.clear();
        part.indices.clear();
        local_ids.clear();
        for triangle in triangles {
            let mut local = [0; 3];
            for (slot, &source_id) in local.iter_mut().zip(triangle) {
                *slot = match local_ids.entry(source_id) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let position = *mesh
                            .positions
                            .get(source_id as usize)
                            .context("mesh index is out of range for glTF")?;
                        // The configured triangle cap keeps local indices within i32.
                        let index = part.positions.len() as u32;
                        part.positions.push(position);
                        entry.insert(index);
                        index
                    }
                };
            }
            part.indices.push(local);
        }

        let name = format!("part-{:05}", part_index + 1);
        let bin_name = format!("{name}.bin");
        let bin_path = directory.path().join(&bin_name);
        let layout = MeshLayout::new(&part, false)?;
        let mut binary =
            File::create(&bin_path).with_context(|| format!("creating {}", bin_path.display()))?;
        write_buffered(&mut binary, &bin_path, |out| write_mesh(out, &part, false))?;

        let mut single = scene(GENERATOR);
        layout.add_to_scene(&mut single, Some(&bin_name), Some(&name));
        let manifest = directory.path().join(format!("{name}.gltf"));
        write_file(&manifest, directory.path(), |out| write_json(out, &single))?;
        layout.add_to_scene(
            &mut combined,
            Some(&format!("{folder}/{bin_name}")),
            Some(&name),
        );
    }
    write_file(path, parent, |out| write_json(out, &combined))?;
    directory.disable_cleanup(true);
    eprintln!(
        "wrote {} glTF parts to {}",
        mesh.indices.len().div_ceil(triangles_per_part),
        directory.path().display()
    );
    Ok(())
}

fn output_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn generated_name(path: &Path) -> Result<&str> {
    path.file_name()
        .and_then(|name| name.to_str())
        .context("invalid generated glTF resource filename")
}

fn scene(generator: &str) -> Value {
    json!({ "asset": { "version": "2.0", "generator": generator }, "scene": 0, "scenes": [{}] })
}

struct MeshLayout {
    vertex_count: u64,
    index_count: u64,
    uv_bytes: u64,
    min: [f32; 3],
    max: [f32; 3],
}

impl MeshLayout {
    fn new(mesh: &Mesh3D, write_uvs: bool) -> Result<Self> {
        let vertex_count = mesh.positions.len() as u64;
        ensure!(
            !write_uvs || mesh.uv.len() == mesh.positions.len(),
            "mesh attribute lengths differ"
        );
        let (min, max) = position_bounds(&mesh.positions)?;
        let max_index = mesh
            .indices
            .iter()
            .flatten()
            .copied()
            .max()
            .context("empty mesh")?;
        ensure!(
            u64::from(max_index) < vertex_count && max_index < u32::MAX,
            "mesh index is out of range for glTF"
        );
        Ok(Self {
            vertex_count,
            index_count: mesh.indices.len() as u64 * 3,
            uv_bytes: if write_uvs { vertex_count * 8 } else { 0 },
            min,
            max,
        })
    }

    fn byte_length(&self) -> u64 {
        self.vertex_count * 12 + self.uv_bytes + self.index_count * 4
    }

    fn add_to_scene(&self, document: &mut Value, uri: Option<&str>, name: Option<&str>) {
        let position_bytes = self.vertex_count * 12;
        let index_bytes = self.index_count * 4;
        let mut resource = json!({ "byteLength": self.byte_length() });
        if let Some(uri) = uri {
            resource["uri"] = json!(uri);
        }
        let buffer = push(&mut document["buffers"], resource);
        let positions = push(
            &mut document["bufferViews"],
            json!({
                "buffer": buffer, "byteLength": position_bytes, "target": 34962
            }),
        );
        let indices = push(
            &mut document["bufferViews"],
            json!({
                "buffer": buffer, "byteOffset": position_bytes + self.uv_bytes, "byteLength": index_bytes, "target": 34963
            }),
        );
        let position_accessor = push(
            &mut document["accessors"],
            json!({
                "bufferView": positions, "componentType": 5126, "count": self.vertex_count, "type": "VEC3", "min": self.min, "max": self.max
            }),
        );
        let index_accessor = push(
            &mut document["accessors"],
            json!({
                "bufferView": indices, "componentType": 5125, "count": self.index_count, "type": "SCALAR"
            }),
        );
        let mut attributes = json!({ "POSITION": position_accessor });
        if self.uv_bytes != 0 {
            let uv = push(
                &mut document["bufferViews"],
                json!({
                    "buffer": buffer, "byteOffset": position_bytes, "byteLength": self.uv_bytes, "target": 34962
                }),
            );
            let uv_accessor = push(
                &mut document["accessors"],
                json!({
                    "bufferView": uv, "componentType": 5126, "count": self.vertex_count, "type": "VEC2"
                }),
            );
            attributes["TEXCOORD_0"] = json!(uv_accessor);
        }
        let mesh = push(
            &mut document["meshes"],
            json!({
                "primitives": [{ "attributes": attributes, "indices": index_accessor }]
            }),
        );
        let mut node = json!({ "mesh": mesh });
        if let Some(name) = name {
            node["name"] = json!(name);
        }
        let node_id = push(&mut document["nodes"], node);
        push(&mut document["scenes"][0]["nodes"], json!(node_id));
    }
}

fn push(array: &mut Value, value: Value) -> usize {
    if array.is_null() {
        *array = json!([]);
    }
    let array = array
        .as_array_mut()
        .expect("glTF property must be an array");
    let index = array.len();
    array.push(value);
    index
}

fn gltf_position([x, y, z]: [f32; 3]) -> [f32; 3] {
    // Convert MSG coordinates to glTF Y-up so Blender imports the original XYZ.
    [x, z, -y]
}

fn position_bounds(positions: &[[f32; 3]]) -> Result<([f32; 3], [f32; 3])> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for &position in positions {
        for (axis, value) in gltf_position(position).into_iter().enumerate() {
            ensure!(value.is_finite(), "mesh contains a non-finite position");
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    Ok((min, max))
}

fn write_mesh(out: &mut impl Write, mesh: &Mesh3D, write_uvs: bool) -> Result<()> {
    write_rows(out, &mesh.positions, |point| {
        gltf_position(point).map(f32::to_bits)
    })?;
    if write_uvs {
        // Blender converts the glTF texture origin back to bottom-left on import.
        write_rows(out, &mesh.uv, |[u, v]| [u.to_bits(), (1.0 - v).to_bits()])?;
    }
    write_rows(out, &mesh.indices, |face| face)
}

fn write_rows<T: Copy, const N: usize>(
    out: &mut impl Write,
    rows: &[[T; N]],
    encode: impl Fn([T; N]) -> [u32; N],
) -> Result<()> {
    let mut block = [[0_u32; N]; 4096];
    for rows in rows.chunks(block.len()) {
        let block = &mut block[..rows.len()];
        for (dst, &src) in block.iter_mut().zip(rows) {
            *dst = encode(src).map(u32::to_le);
        }
        out.write_all(bytemuck::cast_slice(block.as_flattened()))?;
    }
    Ok(())
}

fn write_json(out: &mut impl Write, document: &Value) -> Result<()> {
    serde_json::to_writer_pretty(&mut *out, document)?;
    writeln!(out)?;
    Ok(())
}

fn check_glb_length(length: u64) -> Result<u32> {
    u32::try_from(length).context(
        "mesh exceeds the GLB 4 GiB container limit; use a .gltf output with a .bin sidecar",
    )
}

fn write_glb(
    path: &Path,
    parent: &Path,
    document: &Value,
    byte_length: u64,
    write_mesh: impl FnOnce(&mut BufWriter<&mut File>) -> Result<()>,
) -> Result<()> {
    let mut json = serde_json::to_vec(document)?;
    json.resize(json.len().next_multiple_of(4), b' ');
    let bin_overhead = if byte_length > 0 { 8 } else { 0 };
    let total = check_glb_length(12 + 8 + json.len() as u64 + bin_overhead + byte_length)?;
    write_file(path, parent, |out| {
        out.write_all(b"glTF")?;
        out.write_all(&2_u32.to_le_bytes())?;
        out.write_all(&total.to_le_bytes())?;
        out.write_all(&(json.len() as u32).to_le_bytes())?;
        out.write_all(b"JSON")?;
        out.write_all(&json)?;
        if byte_length > 0 {
            out.write_all(&(byte_length as u32).to_le_bytes())?;
            out.write_all(b"BIN\0")?;
            write_mesh(out)?;
        }
        Ok(())
    })
}

fn write_buffered(
    file: &mut File,
    path: &Path,
    write: impl FnOnce(&mut BufWriter<&mut File>) -> Result<()>,
) -> Result<()> {
    let mut out = BufWriter::with_capacity(256 * 1024, file);
    let result: Result<()> = (|| {
        write(&mut out)?;
        out.flush()?;
        Ok(())
    })();
    result.with_context(|| format!("writing {}", path.display()))
}

fn write_file(
    path: &Path,
    parent: &Path,
    write: impl FnOnce(&mut BufWriter<&mut File>) -> Result<()>,
) -> Result<()> {
    let mut file = NamedTempFile::new_in(parent)
        .with_context(|| format!("creating temporary file for {}", path.display()))?;
    write_buffered(file.as_file_mut(), path, write)?;
    file.persist(path)
        .with_context(|| format!("saving {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glb_rejects_container_overflow_before_writing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("surface.glb");
        let document = json!({ "asset": { "version": "2.0" } });
        let error = write_glb(&path, dir.path(), &document, (1_u64 << 32) - 4, |_| {
            panic!("oversized GLB must fail before geometry is written")
        })
        .unwrap_err();
        assert!(error.to_string().contains("use a .gltf output"));
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn failed_manifest_publish_removes_new_sidecar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("surface.gltf");
        std::fs::create_dir(&path)?;
        let mesh = Mesh3D {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![[0, 1, 2]],
            ..Mesh3D::default()
        };

        assert!(write(&path, &mesh, false, Container::External, "msg-isosurface").is_err());
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
        assert!(path.is_dir());
        Ok(())
    }

    #[test]
    fn multipart_scene_and_standalone_parts_share_locally_indexed_buffers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("surface.gltf");
        let mesh = Mesh3D {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            indices: vec![[0, 1, 2], [2, 3, 0]],
            ..Mesh3D::default()
        };
        write_label_parts(&path, &mesh, 1)?;
        let combined: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        assert_eq!(combined["scenes"][0]["nodes"], json!([0, 1]));

        for (part, indices) in mesh.indices.iter().enumerate() {
            let uri = combined["buffers"][part]["uri"].as_str().unwrap();
            let binary = dir.path().join(uri);
            let single: Value =
                serde_json::from_slice(&std::fs::read(binary.with_extension("gltf"))?)?;
            assert_eq!(single["buffers"][0]["uri"], generated_name(&binary)?);
            assert_eq!(combined["bufferViews"][2 * part]["buffer"], part);
            let mut expected = Vec::new();
            for &index in indices {
                for value in gltf_position(mesh.positions[index as usize]) {
                    expected.extend(value.to_le_bytes());
                }
            }
            for index in 0..3_u32 {
                expected.extend(index.to_le_bytes());
            }
            assert_eq!(std::fs::read(binary)?, expected);
        }
        Ok(())
    }
}
