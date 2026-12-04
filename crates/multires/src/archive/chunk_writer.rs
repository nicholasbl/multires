use std::io::{BufWriter, Seek};

use glam::IVec3;
use rayon::prelude::*;

use super::*;

pub struct MsgChunkField<'a> {
    pub time: f64,
    pub geometry: MsgGeometry,
    pub bounds: UVec3,
    pub field: &'a str,
    pub scalar_type: MsgScalarType,
    pub normalization: Option<MsgNormalization>,
}

pub enum MsgChunkSamples {
    Labels(Vec<Option<u16>>),
    Continuous(Vec<Option<f64>>),
}

/// Write a single-level field from lexicographically ordered chunk keys.
/// Each row holds a full chunk in x-fastest order, with `None` for absent cells.
/// Both files must be empty or disposable and must refer to different files.
/// The destination must be readable for building continuous-field acceleration.
/// Only chunk metadata and bounded batches of samples and masks are held in memory.
pub fn write_msg_chunks(
    field: MsgChunkField<'_>,
    chunks: impl IntoIterator<Item = Result<(UVec3, MsgChunkSamples)>>,
    mask_scratch: &mut File,
    dest: &mut File,
) -> Result<()> {
    ensure!(!field.field.is_empty(), "field name cannot be empty");
    if let Some(bounds) = field.normalization {
        ensure!(
            field.scalar_type.is_continuous()
                && bounds.min.is_finite()
                && bounds.max.is_finite()
                && bounds.min < bounds.max,
            "invalid field normalization"
        );
    }
    MsgDataset::new(
        field.time,
        field.geometry,
        vec![MsgLevel {
            index_origin: IVec3::ZERO,
            point_extent: field.bounds,
            scale: glam::DVec3::ONE,
            refinement_ratio_from_coarse: None,
        }],
    )?;

    dest.set_len(0)?;
    dest.rewind()?;
    let mut output = BufWriter::new(&mut *dest);
    output.write_all(&MSG_FORMAT_MAGIC.to_le_bytes())?;
    output.write_all(&MSG_FORMAT_VERSION.to_le_bytes())?;
    mask_scratch.set_len(0)?;
    mask_scratch.rewind()?;
    let mut masks = BufWriter::new(&mut *mask_scratch);
    let mut mask_length = 0;
    let mut payload_length = 0;
    let mut records = Vec::<ScalarChunkRecord>::new();
    for chunk in chunks {
        let (key, samples) = chunk?;
        ensure!(
            records
                .last()
                .is_none_or(|previous| previous.key < key.to_array()),
            "scalar chunks must be unique and sorted"
        );
        use chunk_codec::encode_optional_chunk;
        let bounds = field.bounds.to_array();
        let normalized = |value: f64| -> Result<f64> {
            ensure!(
                field.normalization.is_none() || (0.0..=1.0).contains(&value),
                "normalized sample is outside [0, 1]"
            );
            Ok(value)
        };
        let encoded = match (field.scalar_type, samples) {
            (MsgScalarType::LabelU8, MsgChunkSamples::Labels(values)) => {
                encode_optional_chunk(key, bounds, &values, |value| Ok(u8::try_from(value)?))
            }
            (MsgScalarType::LabelU16, MsgChunkSamples::Labels(values)) => {
                encode_optional_chunk(key, bounds, &values, Ok::<u16, _>)
            }
            (MsgScalarType::F32, MsgChunkSamples::Continuous(values)) => {
                encode_optional_chunk(key, bounds, &values, |value| Ok(normalized(value)? as f32))
            }
            (MsgScalarType::F64, MsgChunkSamples::Continuous(values)) => {
                encode_optional_chunk(key, bounds, &values, normalized)
            }
            _ => bail!("chunk samples do not match the field type"),
        }?;
        records.push(encoded.write(
            &mut masks,
            &mut output,
            &mut mask_length,
            &mut payload_length,
        )?);
    }
    masks.flush()?;
    drop(masks);
    let mut offset = PREFIX_LENGTH + payload_length;
    let data_payloads = raw_block(PREFIX_LENGTH, payload_length);
    let data_masks = copy_masks(mask_scratch, &mut output, &mut offset, mask_length)?;

    let decoded_type = scalar_type_tag(field.scalar_type);
    let directory = ScalarGridRecord {
        bounds: field.bounds.to_array(),
        decoded_type,
        chunks: records,
    };
    let data = write_block(
        &mut output,
        &mut offset,
        &rkyv::to_bytes::<Error>(&directory)?,
    )?;
    drop(directory);
    output.flush()?;
    drop(output);

    let cube_bounds = field.bounds.saturating_sub(UVec3::ONE);
    let (active, mask_length, ranges) =
        if field.scalar_type.is_continuous() && cube_bounds.min_element() > 0 {
            // SAFETY: The caller owns the destination exclusively. We flush before
            // mapping it and drop the read-only mapping before writing any more blocks.
            let mapped = unsafe { Mmap::map(&*dest) }?;
            let slice = |block: &BlockRecord| {
                mapped
                    .get(block.offset as usize..(block.offset + block.stored_length) as usize)
                    .context("incomplete streamed scalar block")
            };
            let view = chunk_codec::ArchivedScalarGridView {
                directory: rkyv::access::<ArchivedScalarGridRecord, Error>(slice(&data)?)?,
                masks: slice(&data_masks)?,
                payloads: slice(&data_payloads)?,
            };
            build_acceleration(view, &field, cube_bounds, mask_scratch)?
        } else {
            (
                MaskGridRecord {
                    bounds: cube_bounds.to_array(),
                    chunks: Vec::new(),
                },
                0,
                Vec::new(),
            )
        };

    let mut output = BufWriter::new(dest);
    let active_cubes = write_block(&mut output, &mut offset, &rkyv::to_bytes::<Error>(&active)?)?;
    let active_cube_masks = copy_masks(mask_scratch, &mut output, &mut offset, mask_length)?;
    let archive = MsgArchiveHeader {
        chunk_bits: CHUNK_BITS,
        simulation_time: field.time,
        grid_to_world: field.geometry.grid_to_world().to_cols_array(),
        sample_offset: field.geometry.sample_offset().to_array(),
        levels: vec![LevelRecord {
            index_origin: [0; 3],
            point_extent: field.bounds.to_array(),
            scale: [1.0; 3],
            refinement_ratio: [0; 3],
        }],
        fields: vec![FieldRecord {
            name: field.field.to_owned(),
            scalar_type: decoded_type,
            error_tolerance_kind: 0,
            error_absolute: 0.0,
            error_relative_percent: 0.0,
            levels: vec![FieldLevelRecord {
                data,
                data_masks,
                data_payloads,
                value_ranges: ranges,
                active_cubes,
                active_cube_masks,
            }],
        }],
    };
    write_normalizations(
        std::iter::once(field.normalization),
        &mut output,
        &mut offset,
    )?;
    output.write_all(&rkyv::to_bytes::<Error>(&archive)?)?;
    output.write_all(&offset.to_le_bytes())?;
    output.flush()?;
    Ok(())
}

fn build_acceleration(
    view: chunk_codec::ArchivedScalarGridView<'_>,
    field: &MsgChunkField<'_>,
    cube_bounds: UVec3,
    scratch: &mut File,
) -> Result<(MaskGridRecord, u64, Vec<ChunkRangeRecord>)> {
    scratch.set_len(0)?;
    scratch.rewind()?;
    let mut masks = BufWriter::new(scratch);
    let mut directory = MaskGridRecord {
        bounds: cube_bounds.to_array(),
        chunks: Vec::new(),
    };
    let mut ranges = Vec::new();
    let mut mask_length = 0;
    let batch_size = rayon::current_num_threads();
    for batch in view.directory.chunks.chunks(batch_size) {
        let parts = batch
            .par_iter()
            .map_init(
                || {
                    (
                        MsgChunkBuffer::new(field.scalar_type),
                        vec![f64::NAN; HALO_EDGE.pow(3)],
                    )
                },
                |(buffer, halo), chunk| {
                    let key = UVec3::from_array(chunk.key.map(|value| value.to_native()));
                    let origin = key * CHUNK_SIZE;
                    if !origin.cmplt(cube_bounds).all() {
                        return Ok(None);
                    }
                    fill_halo(view, field.bounds, key, buffer, halo)?;
                    let extent = (cube_bounds - origin).min(UVec3::splat(CHUNK_SIZE));
                    Ok(acceleration_chunk(halo, extent, origin))
                },
            )
            .collect::<Vec<Result<_>>>();
        for part in parts {
            let Some((mask, range)) = part? else { continue };
            let (mask_kind, mask_offset) = if mask.iter().all(|&word| word == u64::MAX) {
                (MASK_FULL, 0)
            } else {
                let offset = mask_length;
                for word in mask {
                    masks.write_all(&word.to_le_bytes())?;
                }
                mask_length += (MASK_WORDS * 8) as u64;
                (MASK_DENSE, offset)
            };
            directory.chunks.push(MaskChunkRecord {
                key: (UVec3::from_array(range.chunk_origin) / CHUNK_SIZE).to_array(),
                mask_kind,
                mask_offset,
            });
            ranges.push(range);
        }
    }
    masks.flush()?;
    ranges.sort_unstable_by_key(|range| {
        let [x, y, z] = range.chunk_origin;
        (z, y, x)
    });
    Ok((directory, mask_length, ranges))
}

const HALO_EDGE: usize = CHUNK_SIZE as usize + 1;

fn halo_index(local: UVec3) -> usize {
    local.x as usize + HALO_EDGE * (local.y as usize + HALO_EDGE * local.z as usize)
}

fn fill_halo(
    view: chunk_codec::ArchivedScalarGridView<'_>,
    bounds: UVec3,
    key: UVec3,
    buffer: &mut MsgChunkBuffer,
    halo: &mut [f64],
) -> Result<()> {
    halo.fill(f64::NAN);
    for octant in 0..8 {
        let delta = UVec3::new(octant & 1, (octant >> 1) & 1, octant >> 2);
        if !fill_scalar_chunk(view, bounds, key + delta, buffer)? {
            continue;
        }
        let start = delta * CHUNK_SIZE;
        let extent = buffer.extent().min(UVec3::select(
            delta.cmpeq(UVec3::ZERO),
            UVec3::splat(CHUNK_SIZE),
            UVec3::ONE,
        ));
        for z in 0..extent.z {
            for y in 0..extent.y {
                for x in 0..extent.x {
                    let local = UVec3::new(x, y, z);
                    if let Some(value) = buffer.get_local(local) {
                        halo[halo_index(start + local)] = value;
                    }
                }
            }
        }
    }
    Ok(())
}

fn acceleration_chunk(
    halo: &[f64],
    extent: UVec3,
    origin: UVec3,
) -> Option<([u64; MASK_WORDS], ChunkRangeRecord)> {
    let mut mask = [0; MASK_WORDS];
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for z in 0..extent.z {
        for y in 0..extent.y {
            for x in 0..extent.x {
                let anchor = UVec3::new(x, y, z);
                let base = halo_index(anchor);
                let h = HALO_EDGE;
                let offsets = [0, 1, h, h + 1, h * h, h * h + 1, h * h + h, h * h + h + 1];
                let corners = offsets.map(|offset| halo[base + offset]);
                if corners.iter().all(|value| value.is_finite()) {
                    let index = chunk_local_index(anchor);
                    mask[index / 64] |= 1 << (index % 64);
                    for value in corners {
                        min = min.min(value);
                        max = max.max(value);
                    }
                }
            }
        }
    }
    (min <= max).then_some((
        mask,
        ChunkRangeRecord {
            chunk_origin: origin.to_array(),
            value_min: min,
            value_max: max,
            max_abs_error: 0.0,
        },
    ))
}

fn copy_masks(
    scratch: &mut File,
    dest: &mut impl Write,
    offset: &mut u64,
    length: u64,
) -> Result<BlockRecord> {
    align_writer(dest, offset)?;
    let block = raw_block(*offset, length);
    if length != 0 {
        scratch.rewind()?;
        ensure!(
            std::io::copy(scratch, dest)? == length,
            "incomplete mask scratch file"
        );
    }
    *offset += length;
    Ok(block)
}

fn raw_block(offset: u64, length: u64) -> BlockRecord {
    BlockRecord {
        offset,
        stored_length: length,
        decoded_length: length,
        compression: CompressionRecord::None,
    }
}
