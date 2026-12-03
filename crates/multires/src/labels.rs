//! Exact label selection and exposed-voxel boundary meshing.

use std::collections::{HashMap, HashSet, hash_map::Entry};

use anyhow::{Context, Result, bail, ensure};
use glam::{IVec3, UVec3};
use rayon::prelude::*;

use crate::{
    Mesh3D, MsgDataset, MsgScalarGrid,
    sparse::{Aabb3u, CHUNK_MASK, MASK_WORDS, SparseGrid3, SparseGridChunkView},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelMeshOptions {
    pub field: String,
    pub labels: Vec<u16>,
    pub level: usize,
}

/// Select the union of exact labels. Missing samples are never selected.
pub fn select_labels(values: &MsgScalarGrid, labels: &[u16]) -> Result<SparseGrid3<()>> {
    ensure!(
        values.scalar_type().is_label(),
        "label selection requires a label field"
    );
    ensure!(!labels.is_empty(), "at least one label must be selected");
    let selected = labels.iter().copied().collect::<HashSet<_>>();
    ensure!(
        selected.len() == labels.len(),
        "selected labels contain duplicates"
    );
    if matches!(values, MsgScalarGrid::LabelU8(_)) {
        ensure!(
            labels.iter().all(|&value| value <= u16::from(u8::MAX)),
            "u8 label selection contains a value above 255"
        );
    }

    match values {
        MsgScalarGrid::LabelU8(values) => Ok(select_label_chunks(values, &selected)),
        MsgScalarGrid::LabelU16(values) => Ok(select_label_chunks(values, &selected)),
        _ => bail!("label selection requires a label field"),
    }
}

fn select_label_chunks<T>(values: &SparseGrid3<T>, selected: &HashSet<u16>) -> SparseGrid3<()>
where
    T: Copy + PartialEq + Sync + Into<u16>,
{
    let chunks = values.par_map_chunks(|chunk| match chunk {
        SparseGridChunkView::Uniform { key, value, mask } => selected
            .contains(&value.into())
            .then(|| (key, Box::new(*mask.as_words()))),
        SparseGridChunkView::Dense { key, values, mask } => {
            let mut selection = [0_u64; MASK_WORDS];
            for (word_index, &present) in mask.as_words().iter().enumerate() {
                let mut bits = present;
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    if selected
                        .contains(&values[word_index * u64::BITS as usize + bit as usize].into())
                    {
                        selection[word_index] |= 1 << bit;
                    }
                    bits &= bits - 1;
                }
            }
            selection
                .iter()
                .any(|&bits| bits != 0)
                .then(|| (key, Box::new(selection)))
        }
    });
    let mut mask = SparseGrid3::new(values.bounds());
    for (key, words) in chunks.into_iter().flatten() {
        mask.insert_uniform_chunk(key, (), *words);
    }
    mask
}

/// Mesh the boundary of the union of selected labels.
///
/// Unselected labels, missing samples, and positions beyond the level bounds
/// are outside. Winding points from selected voxels toward outside.
pub fn mesh_labels(dataset: &MsgDataset, options: &LabelMeshOptions) -> Result<Mesh3D> {
    let field = dataset
        .field(&options.field)
        .with_context(|| format!("label field {:?} is absent", options.field))?;
    ensure!(
        field.scalar_type().is_label(),
        "field {:?} is continuous, not labelled",
        options.field
    );
    let level = dataset
        .levels()
        .get(options.level)
        .context("label mesh level is out of bounds")?;
    let values = field
        .levels()
        .get(options.level)
        .context("label field level is absent")?
        .values();
    let mask = select_labels(values, &options.labels)?;
    mesh_label_mask(&mask, dataset.geometry(), level.index_origin, level.scale)
}

pub fn mesh_label_mask(
    mask: &SparseGrid3<()>,
    geometry: crate::MsgGeometry,
    index_origin: IVec3,
    level_scale: glam::DVec3,
) -> Result<Mesh3D> {
    let mut mesh = Mesh3D::default();
    let mut boundary_vertices = HashMap::new();
    let mut remap = Vec::new();
    let chunks = mask.chunk_aabbs();
    // Bound the temporary mesh data and merge in chunk order for stable indices.
    for batch in chunks.chunks(rayon::current_num_threads().saturating_mul(2)) {
        let parts = batch
            .par_iter()
            .map(|&bounds| mesh_label_chunk(mask, bounds))
            .collect::<Vec<_>>();
        for part in parts {
            remap.clear();
            for key in part.vertices {
                let lattice = key.0;
                // Interior corners cannot be referenced by another chunk.
                let on_boundary = (lattice & UVec3::splat(CHUNK_MASK))
                    .cmpeq(UVec3::ZERO)
                    .any();
                let entry = on_boundary.then(|| boundary_vertices.entry(key));
                let id = match entry {
                    Some(Entry::Occupied(slot)) => *slot.get(),
                    slot => {
                        let id = u32::try_from(mesh.positions.len())
                            .context("label mesh exceeds u32 vertices")?;
                        let local = lattice.as_dvec3() - glam::DVec3::splat(0.5);
                        let position = geometry
                            .point_position_to_world(index_origin, level_scale, local)
                            .as_vec3()
                            .to_array();
                        mesh.positions.push(position);
                        if let Some(Entry::Vacant(slot)) = slot {
                            slot.insert(id);
                        }
                        id
                    }
                };
                remap.push(id);
            }
            for quad in part.quads {
                let [a, b, c, d] = quad.map(|id| remap[id as usize]);
                mesh.indices.extend([[a, b, c], [a, c, d]]);
            }
        }
    }
    Ok(mesh)
}

#[derive(Default)]
struct ChunkMesh {
    // Lattice corner and the representative voxel of its incident component.
    vertices: Vec<(UVec3, UVec3)>,
    quads: Vec<[u32; 4]>,
}

fn mesh_label_chunk(mask: &SparseGrid3<()>, bounds: Aabb3u) -> ChunkMesh {
    let mut mesh = ChunkMesh::default();
    let mut vertex_ids = HashMap::new();
    mask.for_each_present_in_aabb(bounds, |voxel, ()| {
        for (offset, corners) in face_definitions(voxel) {
            if mask.get(voxel.wrapping_add(offset.as_uvec3())).is_some() {
                continue;
            }
            let quad = corners.map(|lattice| {
                let key = (lattice, incident_component(mask, lattice, voxel));
                *vertex_ids.entry(key).or_insert_with(|| {
                    // At most eight vertices per voxel in this chunk.
                    let id = mesh.vertices.len() as u32;
                    mesh.vertices.push(key);
                    id
                })
            });
            mesh.quads.push(quad);
        }
    });
    mesh
}

fn incident_component(mask: &SparseGrid3<()>, lattice: UVec3, source: UVec3) -> UVec3 {
    // At most eight voxels touch a lattice corner.
    let mut queue = [source; 8];
    let mut head = 0;
    let mut len = 1;
    let mut representative = source;
    let incident_min = lattice.saturating_sub(UVec3::ONE);
    while head < len {
        let voxel = queue[head];
        head += 1;
        if (voxel.z, voxel.y, voxel.x) < (representative.z, representative.y, representative.x) {
            representative = voxel;
        }
        for offset in [
            IVec3::X,
            -IVec3::X,
            IVec3::Y,
            -IVec3::Y,
            IVec3::Z,
            -IVec3::Z,
        ] {
            let candidate = voxel.wrapping_add(offset.as_uvec3());
            if candidate.cmpge(incident_min).all()
                && candidate.cmple(lattice).all()
                && !queue[..len].contains(&candidate)
                && mask.get(candidate).is_some()
            {
                queue[len] = candidate;
                len += 1;
            }
        }
    }
    representative
}

fn face_definitions(voxel: UVec3) -> [(IVec3, [UVec3; 4]); 6] {
    let p = voxel;
    [
        (
            -IVec3::X,
            [p, p + UVec3::Z, p + UVec3::Y + UVec3::Z, p + UVec3::Y],
        ),
        (
            IVec3::X,
            [
                p + UVec3::X,
                p + UVec3::X + UVec3::Y,
                p + UVec3::ONE,
                p + UVec3::X + UVec3::Z,
            ],
        ),
        (
            -IVec3::Y,
            [p, p + UVec3::X, p + UVec3::X + UVec3::Z, p + UVec3::Z],
        ),
        (
            IVec3::Y,
            [
                p + UVec3::Y,
                p + UVec3::Y + UVec3::Z,
                p + UVec3::ONE,
                p + UVec3::X + UVec3::Y,
            ],
        ),
        (
            -IVec3::Z,
            [p, p + UVec3::Y, p + UVec3::X + UVec3::Y, p + UVec3::X],
        ),
        (
            IVec3::Z,
            [
                p + UVec3::Z,
                p + UVec3::X + UVec3::Z,
                p + UVec3::ONE,
                p + UVec3::Y + UVec3::Z,
            ],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DMat4, DVec3};

    #[test]
    fn union_omits_internal_label_faces() -> Result<()> {
        let mut values = MsgScalarGrid::new(UVec3::new(2, 1, 1), crate::MsgScalarType::LabelU8);
        values
            .write_u8_values(Aabb3u::full_grid(values.bounds()), &[1, 2])
            .map_err(|error| anyhow::anyhow!("writing labels: {error:?}"))?;
        let mask = select_labels(&values, &[1, 2])?;
        let mesh = mesh_label_mask(
            &mask,
            crate::cell_center_to_point_geometry(DMat4::IDENTITY)?,
            IVec3::ZERO,
            DVec3::ONE,
        )?;
        assert_eq!(mesh.indices.len(), 20);
        Ok(())
    }

    #[test]
    fn corner_contacts_keep_distinct_vertices() -> Result<()> {
        let mut mask = SparseGrid3::new(UVec3::splat(2));
        mask.set(UVec3::ZERO, ());
        mask.set(UVec3::ONE, ());
        let mesh = mesh_label_mask(
            &mask,
            crate::cell_center_to_point_geometry(DMat4::IDENTITY)?,
            IVec3::ZERO,
            DVec3::ONE,
        )?;
        assert_eq!(mesh.positions.len(), 16);
        Ok(())
    }

    #[test]
    fn chunk_seams_join_faces_but_keep_edge_contacts_distinct() -> Result<()> {
        use crate::{MsgScalarType, sparse::CHUNK_SIZE};

        let mut values = MsgScalarGrid::new(UVec3::splat(CHUNK_SIZE + 2), MsgScalarType::LabelU16);
        let corner = UVec3::splat(CHUNK_SIZE - 1);
        assert!(values.set(corner, 0.0));
        assert!(values.set(corner + UVec3::X, 2000.0));
        assert!(values.set(corner + UVec3::ONE, 2000.0));
        assert!(values.set(corner - UVec3::X, 1.0));
        let mask = select_labels(&values, &[0, 2000])?;
        assert_eq!(mask.present_voxel_count(), 3);

        let geometry = crate::cell_center_to_point_geometry(DMat4::IDENTITY)?;
        let generate = || mesh_label_mask(&mask, geometry, IVec3::ZERO, DVec3::ONE);
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()?
            .install(generate)?;
        let multi = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()?
            .install(generate)?;
        assert_eq!(multi.positions.len(), 20);
        assert_eq!(multi.indices.len(), 32);
        assert_eq!(multi.positions, single.positions);
        assert_eq!(multi.indices, single.indices);
        Ok(())
    }
}
