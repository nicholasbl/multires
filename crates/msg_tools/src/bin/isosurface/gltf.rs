use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use multires::Mesh3D;
use serde_json::{Value, json};
use tempfile::NamedTempFile;

pub(super) enum Container {
    External,
    Binary,
}

pub(super) fn write(
    path: &Path,
    mesh: &Mesh3D,
    write_uvs: bool,
    container: Container,
) -> Result<()> {
    let mut document = json!({
        "asset": { "version": "2.0", "generator": "msg-isosurface" },
        "scene": 0,
        "scenes": [{}],
    });
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if mesh.indices.is_empty() {
        return match container {
            Container::External => write_file(path, parent, |out| write_json(out, &document)),
            Container::Binary => write_glb(path, parent, &document, 0, |_| Ok(())),
        };
    }

    let vertex_count = mesh.positions.len() as u64;
    let index_count = mesh.indices.len() as u64 * 3;
    let position_bytes = vertex_count * 12;
    let uv_bytes = if write_uvs { vertex_count * 8 } else { 0 };
    let index_bytes = index_count * 4;
    let byte_length = position_bytes + uv_bytes + index_bytes;
    if matches!(container, Container::Binary) {
        check_glb_length(byte_length)?;
    }
    ensure!(
        !write_uvs || mesh.uv.len() == mesh.positions.len(),
        "mesh attribute lengths differ"
    );

    let (min, max) = position_bounds(&mesh.positions)?;
    let max_index = mesh.indices.iter().flatten().copied().max().unwrap();
    ensure!(
        u64::from(max_index) < vertex_count && max_index < u32::MAX,
        "mesh index is out of range for glTF"
    );

    let mut attributes = json!({ "POSITION": 0 });
    let mut views = vec![
        json!({ "buffer": 0, "byteLength": position_bytes, "target": 34962 }),
        json!({ "buffer": 0, "byteOffset": position_bytes + uv_bytes, "byteLength": index_bytes, "target": 34963 }),
    ];
    let mut accessors = vec![
        json!({ "bufferView": 0, "componentType": 5126, "count": vertex_count, "type": "VEC3", "min": min, "max": max }),
        json!({ "bufferView": 1, "componentType": 5125, "count": index_count, "type": "SCALAR" }),
    ];
    if write_uvs {
        attributes["TEXCOORD_0"] = json!(2);
        views.push(json!({ "buffer": 0, "byteOffset": position_bytes, "byteLength": uv_bytes, "target": 34962 }));
        accessors.push(json!({ "bufferView": 2, "componentType": 5126, "count": vertex_count, "type": "VEC2" }));
    }
    document["scenes"][0]["nodes"] = json!([0]);
    document["nodes"] = json!([{ "mesh": 0 }]);
    document["meshes"] = json!([{ "primitives": [{ "attributes": attributes, "indices": 1 }] }]);
    document["bufferViews"] = json!(views);
    document["accessors"] = json!(accessors);
    document["buffers"] = json!([{ "byteLength": byte_length }]);

    match container {
        Container::External => {
            // Give each export its own buffer so a failed or concurrent write
            // cannot invalidate a manifest that already references a buffer.
            let mut buffer = tempfile::Builder::new()
                .prefix("msg-isosurface-")
                .rand_bytes(12)
                .suffix(".bin")
                .tempfile_in(parent)
                .with_context(|| format!("creating binary buffer for {}", path.display()))?;
            let bin = buffer.path().to_path_buf();
            let name = bin
                .file_name()
                .and_then(|name| name.to_str())
                .context("invalid generated buffer filename")?;
            document["buffers"][0]["uri"] = json!(name);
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
        Container::Binary => write_glb(path, parent, &document, byte_length, |out| {
            write_mesh(out, mesh, write_uvs)
        }),
    }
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

        assert!(write(&path, &mesh, false, Container::External).is_err());
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
        assert!(path.is_dir());
        Ok(())
    }
}
