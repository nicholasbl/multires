use std::{
    cmp::Reverse,
    collections::BTreeSet,
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use glam::{DMat4, DVec3, UVec3};
use multires::{
    MappedMsgArchive, MsgArchiveFieldLevel, MsgChunkBuffer, MsgGeometry, MsgScalarType,
    archive::{MsgChunkField, MsgChunkSamples, write_msg_chunks},
    sparse::{CHUNK_SIZE, CHUNK_VOLUME},
};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(about = "Build a chunked preview pyramid for a label or floating-point MSG field")]
struct Args {
    input: PathBuf,
    field: String,
    /// Output JSON manifest. Preview data is written beside it.
    output: PathBuf,
    /// Source MSG level. Required when the archive contains multiple levels.
    #[arg(long)]
    level: Option<usize>,
    /// Maximum number of generated mips. By default stop when one chunk can hold the preview.
    #[arg(long)]
    levels: Option<NonZeroUsize>,
}

#[derive(Serialize)]
struct Manifest<'a> {
    version: u32,
    field: &'a str,
    scalar_type: &'a str,
    chunk_size: u32,
    levels: Vec<Mip>,
}

#[derive(Serialize)]
struct Mip {
    archive: PathBuf,
    archive_level: usize,
    extent: [u32; 3],
    sample_to_world: [f64; 16],
    label_presence: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scalar_ranges: Option<PathBuf>,
}

fn main() -> Result<()> {
    run(Args::parse())
}

fn run(args: Args) -> Result<()> {
    let input = args.input.canonicalize()?;
    let parent = args
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    let output = parent.join(args.output.file_name().context("missing output filename")?);
    ensure!(
        output != input && output.canonicalize().ok().as_ref() != Some(&input),
        "pyramid manifest cannot replace the source archive"
    );

    let mapped = MappedMsgArchive::open(&input)?;
    let archive = mapped.view()?;
    let field = archive
        .field(&args.field)
        .with_context(|| format!("field {:?} is absent", args.field))?;
    let scalar_type = field.scalar_type();
    let normalization = field.normalization();
    let source_level = match args.level {
        Some(level) => level,
        None => {
            ensure!(
                archive.level_count() == 1,
                "--level is required for a multilevel MSG archive"
            );
            0
        }
    };
    let info = archive
        .levels()
        .nth(source_level)
        .context("source level is out of bounds")?;
    let source = field.level(source_level)?;
    let geometry = archive.geometry();
    let scale = DVec3::from_array(info.scale);
    let origin = DVec3::new(
        f64::from(info.index_origin[0]),
        f64::from(info.index_origin[1]),
        f64::from(info.index_origin[2]),
    );
    let mut transform = geometry.grid_to_world()
        * DMat4::from_translation((origin + geometry.sample_offset()) * scale)
        * DMat4::from_scale(scale);
    let mut manifest = Manifest {
        version: 1,
        field: &args.field,
        scalar_type: match scalar_type {
            MsgScalarType::LabelU8 => "u8",
            MsgScalarType::LabelU16 => "u16",
            MsgScalarType::F32 => "f32",
            MsgScalarType::F64 => "f64",
        },
        chunk_size: CHUNK_SIZE,
        levels: vec![Mip {
            archive: relative_path(&input, &parent),
            archive_level: source_level,
            extent: info.point_extent,
            sample_to_world: transform.to_cols_array(),
            label_presence: None,
            scalar_ranges: None,
        }],
    };

    let mut directory = tempfile::Builder::new()
        .prefix("msg-pyramid-")
        .tempdir_in(&parent)?;
    let directory_name = PathBuf::from(
        directory
            .path()
            .file_name()
            .context("missing mip directory name")?,
    );
    let mut mask_scratch = tempfile::tempfile_in(directory.path())?;
    let mut previous_archive = None;
    let mut previous_summary: Option<SummaryIndex> = None;
    let max_levels = args.levels.map_or(usize::MAX, NonZeroUsize::get);
    for mip in 1..=max_levels {
        let previous_view = previous_archive
            .as_ref()
            .map(MappedMsgArchive::view)
            .transpose()?;
        let previous = match &previous_view {
            Some(view) => view
                .field(&args.field)
                .context("preview field is missing")?
                .level(0)?,
            None => source,
        };
        let old_extent = previous.bounds();
        if old_extent == UVec3::ONE {
            break;
        }
        let factor = UVec3::select(old_extent.cmpgt(UVec3::ONE), UVec3::splat(2), UVec3::ONE);
        let extent = old_extent / factor + old_extent % factor;
        let factor = factor.as_dvec3();
        transform = transform
            * DMat4::from_translation((factor - DVec3::ONE) * 0.5)
            * DMat4::from_scale(factor);
        let mip_geometry = MsgGeometry::point_centered(transform)?;
        let name = format!("mip-{mip:02}.msg");
        let suffix = if scalar_type.is_label() {
            "labels"
        } else {
            "ranges"
        };
        let summary_name = format!("mip-{mip:02}.{suffix}");
        let path = directory.path().join(&name);
        let summary_path = directory.path().join(&summary_name);
        let mut archive_output = File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)?;
        let mut summary = if scalar_type.is_label() {
            SummaryWriter::Labels(PresenceWriter::new(&summary_path)?)
        } else {
            SummaryWriter::Continuous(RangeWriter::new(&summary_path)?)
        };

        let mut keys: Vec<_> = previous
            .chunk_keys()
            .map(|key| (key / UVec3::splat(2)).to_array())
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let collect_summary = previous_summary.is_none();
        let chunks = keys
            .chunks(rayon::current_num_threads())
            .flat_map(|batch| {
                batch
                    .par_iter()
                    .map_init(
                        || MsgChunkBuffer::new(scalar_type),
                        |buffer, &key| {
                            let key = UVec3::from_array(key);
                            let (voxels, summary) =
                                downsample_chunk(&previous, key, buffer, collect_summary)?;
                            Ok((key, voxels, summary))
                        },
                    )
                    .collect::<Vec<Result<_>>>()
            })
            .map(|chunk| {
                let (key, voxels, mut chunk_summary) = chunk?;
                if let Some(index) = &mut previous_summary {
                    index.inherit(key, &mut chunk_summary)?;
                }
                summary.write(key, chunk_summary)?;
                Ok((key, voxels))
            });
        write_msg_chunks(
            MsgChunkField {
                time: archive.simulation_time(),
                geometry: mip_geometry,
                bounds: extent,
                field: &args.field,
                scalar_type,
                normalization,
            },
            chunks,
            &mut mask_scratch,
            &mut archive_output,
        )
        .with_context(|| format!("writing mip {mip} to {}", path.display()))?;
        previous_summary = Some(summary.finish(&summary_path)?);
        previous_archive = Some(MappedMsgArchive::open(&path)?);
        manifest.levels.push(Mip {
            archive: directory_name.join(name),
            archive_level: 0,
            extent: extent.to_array(),
            sample_to_world: transform.to_cols_array(),
            label_presence: scalar_type
                .is_label()
                .then(|| directory_name.join(&summary_name)),
            scalar_ranges: scalar_type
                .is_continuous()
                .then(|| directory_name.join(&summary_name)),
        });
        eprintln!("wrote mip {mip} ({extent})");
        if args.levels.is_none() && extent.max_element() <= CHUNK_SIZE {
            break;
        }
    }

    let mut staged = tempfile::NamedTempFile::new_in(&parent)?;
    {
        let mut writer = BufWriter::new(staged.as_file_mut());
        serde_json::to_writer_pretty(&mut writer, &manifest)?;
        writeln!(&mut writer)?;
        writer.flush()?;
    }
    staged
        .persist(&output)
        .with_context(|| format!("publishing {}", output.display()))?;
    if manifest.levels.len() > 1 {
        directory.disable_cleanup(true);
    }
    eprintln!("wrote {}", output.display());
    Ok(())
}

fn relative_path(path: &Path, base: &Path) -> PathBuf {
    let path_components: Vec<_> = path.components().collect();
    let base_components: Vec<_> = base.components().collect();
    let shared = path_components
        .iter()
        .zip(&base_components)
        .take_while(|(a, b)| a == b)
        .count();
    if shared == 0 {
        return path.to_path_buf();
    }
    let mut relative = PathBuf::new();
    for _ in shared..base_components.len() {
        relative.push("..");
    }
    relative.extend(&path_components[shared..]);
    relative
}

fn children(key: UVec3) -> impl Iterator<Item = (UVec3, UVec3)> {
    (0..8).map(move |index| {
        let octant = UVec3::new(index & 1, (index >> 1) & 1, (index >> 2) & 1);
        (octant, key * 2 + octant)
    })
}

fn downsample_chunk(
    previous: &MsgArchiveFieldLevel<'_>,
    key: UVec3,
    buffer: &mut MsgChunkBuffer,
    collect_summary: bool,
) -> Result<(MsgChunkSamples, ChunkSummary)> {
    if previous.scalar_type().is_label() {
        let mut voxels = vec![None; CHUNK_VOLUME];
        let mut labels = BTreeSet::new();
        for_each_child_group(previous, key, buffer, |index, group| {
            let mut typed = [0_u16; 8];
            for (slot, &sample) in typed.iter_mut().zip(group) {
                *slot = sample as u16;
                if collect_summary {
                    labels.insert(*slot);
                }
            }
            voxels[index] = mode(&mut typed[..group.len()]);
        })?;
        Ok((
            MsgChunkSamples::Labels(voxels),
            ChunkSummary::Labels(labels),
        ))
    } else {
        let mut voxels = vec![None; CHUNK_VOLUME];
        let mut range = SampleRange::EMPTY;
        for_each_child_group(previous, key, buffer, |index, group| {
            if !group.is_empty() {
                let mut group_range = SampleRange::EMPTY;
                for &value in group {
                    group_range.include(value);
                }
                if collect_summary {
                    range.merge(group_range);
                }
                voxels[index] = Some(mean(group, group_range));
            }
        })?;
        Ok((
            MsgChunkSamples::Continuous(voxels),
            ChunkSummary::Continuous(range),
        ))
    }
}

fn for_each_child_group(
    previous: &MsgArchiveFieldLevel<'_>,
    key: UVec3,
    buffer: &mut MsgChunkBuffer,
    mut visit: impl FnMut(usize, &[f64]),
) -> Result<()> {
    for (octant, child) in children(key) {
        if !previous.fill_chunk(child, buffer)? {
            continue;
        }
        let extent = buffer.extent();
        let base = octant * (CHUNK_SIZE / 2);
        for z in (0..extent.z).step_by(2) {
            for y in (0..extent.y).step_by(2) {
                for x in (0..extent.x).step_by(2) {
                    let origin = UVec3::new(x, y, z);
                    let mut samples = [0.0; 8];
                    let mut count = 0;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let local = origin + UVec3::new(dx, dy, dz);
                                if let Some(value) = buffer.get_local(local) {
                                    samples[count] = value;
                                    count += 1;
                                }
                            }
                        }
                    }
                    let p = base + origin / 2;
                    let index = p.x + CHUNK_SIZE * (p.y + CHUNK_SIZE * p.z);
                    visit(index as usize, &samples[..count]);
                }
            }
        }
    }
    Ok(())
}

fn mean(samples: &[f64], range: SampleRange) -> f64 {
    let count = samples.len() as f64;
    let sum: f64 = samples.iter().sum();
    let value = if sum.is_finite() {
        sum / count
    } else {
        // Finite f64 inputs can still overflow when summed.
        let scale = range.min.abs().max(range.max.abs());
        let scaled: f64 = samples.iter().map(|value| value / scale).sum();
        (scaled / count).clamp(-1.0, 1.0) * scale
    };
    value.clamp(range.min, range.max)
}

#[derive(Clone, Copy)]
struct SampleRange {
    min: f64,
    max: f64,
}

impl SampleRange {
    const EMPTY: Self = Self {
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };

    fn include(&mut self, value: f64) {
        self.min = self.min.min(value);
        self.max = self.max.max(value);
    }

    fn merge(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }
}

enum ChunkSummary {
    Labels(BTreeSet<u16>),
    Continuous(SampleRange),
}

enum SummaryWriter {
    Labels(PresenceWriter),
    Continuous(RangeWriter),
}

impl SummaryWriter {
    fn write(&mut self, key: UVec3, summary: ChunkSummary) -> Result<()> {
        match (self, summary) {
            (Self::Labels(writer), ChunkSummary::Labels(labels)) => writer.write(key, labels),
            (Self::Continuous(writer), ChunkSummary::Continuous(range)) => writer.write(key, range),
            _ => unreachable!("summary type is fixed by the field"),
        }
    }

    fn finish(self, path: &Path) -> Result<SummaryIndex> {
        match self {
            Self::Labels(writer) => Ok(SummaryIndex::Labels(writer.finish(path)?)),
            Self::Continuous(mut writer) => {
                writer.file.flush()?;
                Ok(SummaryIndex::Continuous(writer.entries))
            }
        }
    }
}

enum SummaryIndex {
    Labels(PresenceReader),
    Continuous(Vec<([u32; 3], SampleRange)>),
}

impl SummaryIndex {
    fn inherit(&mut self, key: UVec3, summary: &mut ChunkSummary) -> Result<()> {
        for (_, child) in children(key) {
            match (&mut *self, &mut *summary) {
                (Self::Labels(reader), ChunkSummary::Labels(labels)) => {
                    reader.read_into(child, labels)?
                }
                (Self::Continuous(entries), ChunkSummary::Continuous(range)) => {
                    if let Ok(index) =
                        entries.binary_search_by_key(&child.to_array(), |entry| entry.0)
                    {
                        range.merge(entries[index].1);
                    }
                }
                _ => unreachable!("summary type is fixed by the field"),
            }
        }
        Ok(())
    }
}

struct RangeWriter {
    file: BufWriter<File>,
    entries: Vec<([u32; 3], SampleRange)>,
}

impl RangeWriter {
    fn new(path: &Path) -> Result<Self> {
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(b"MSGRNG1\0")?;
        Ok(Self {
            file,
            entries: Vec::new(),
        })
    }

    fn write(&mut self, key: UVec3, range: SampleRange) -> Result<()> {
        ensure!(
            range.min.is_finite() && range.max.is_finite() && range.min <= range.max,
            "missing scalar range for populated brick"
        );
        let key = key.to_array();
        for axis in key {
            self.file.write_all(&axis.to_le_bytes())?;
        }
        self.file.write_all(&range.min.to_le_bytes())?;
        self.file.write_all(&range.max.to_le_bytes())?;
        self.entries.push((key, range));
        Ok(())
    }
}

/// Ties go to the smallest label ID.
fn mode(labels: &mut [u16]) -> Option<u16> {
    labels.sort_unstable();
    labels
        .chunk_by(|a, b| a == b)
        .max_by_key(|run| (run.len(), Reverse(run[0])))
        .map(|run| run[0])
}

struct PresenceEntry {
    key: [u32; 3],
    offset: u64,
    count: u32,
}

struct PresenceWriter {
    file: BufWriter<File>,
    offset: u64,
    entries: Vec<PresenceEntry>,
}

impl PresenceWriter {
    fn new(path: &Path) -> Result<Self> {
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(b"MSGLBL1\0")?;
        Ok(Self {
            file,
            offset: 8,
            entries: Vec::new(),
        })
    }

    fn write(&mut self, key: UVec3, labels: BTreeSet<u16>) -> Result<()> {
        let count = u32::try_from(labels.len())?;
        self.entries.push(PresenceEntry {
            key: key.to_array(),
            offset: self.offset,
            count,
        });
        for label in labels {
            self.file.write_all(&label.to_le_bytes())?;
        }
        self.offset += 2 * u64::from(count);
        Ok(())
    }

    fn finish(mut self, path: &Path) -> Result<PresenceReader> {
        for entry in &self.entries {
            for axis in entry.key {
                self.file.write_all(&axis.to_le_bytes())?;
            }
            self.file.write_all(&entry.offset.to_le_bytes())?;
            self.file.write_all(&entry.count.to_le_bytes())?;
        }
        self.file
            .write_all(&(self.entries.len() as u64).to_le_bytes())?;
        self.file.flush()?;
        Ok(PresenceReader {
            file: BufReader::new(File::open(path)?),
            entries: self.entries,
        })
    }
}

struct PresenceReader {
    file: BufReader<File>,
    entries: Vec<PresenceEntry>,
}

impl PresenceReader {
    fn read_into(&mut self, key: UVec3, labels: &mut BTreeSet<u16>) -> Result<()> {
        let Ok(i) = self
            .entries
            .binary_search_by_key(&key.to_array(), |entry| entry.key)
        else {
            return Ok(());
        };
        let entry = &self.entries[i];
        self.file.seek(SeekFrom::Start(entry.offset))?;
        for _ in 0..entry.count {
            let mut label = [0; 2];
            self.file.read_exact(&mut label)?;
            labels.insert(u16::from_le_bytes(label));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use glam::IVec3;
    use multires::{
        MsgDataset, MsgField, MsgFieldLevel, MsgLevel, MsgScalarGrid, MsgScalarType,
        MsgWriteOptions, write_msg,
    };
    use serde_json::Value;

    use super::*;

    #[test]
    fn mip_preserves_geometry_and_brick_presence_when_label_loses_vote() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let input = directory.path().join("labels.msg");
        let output = directory.path().join("preview.json");
        let extent = UVec3::new(65, 3, 1);
        let geometry = MsgGeometry::new(DMat4::from_rotation_z(0.7), DVec3::splat(0.5))?;
        let origin = IVec3::new(-5, 6, 8);
        let scale = DVec3::new(2.0, 1.0, 0.5);
        let mut dataset = MsgDataset::new(
            1.25,
            geometry,
            vec![MsgLevel {
                index_origin: origin,
                point_extent: extent,
                scale,
                refinement_ratio_from_coarse: None,
            }],
        )?;
        let mut values = MsgScalarGrid::new(extent, MsgScalarType::LabelU16);
        for x in 62..65 {
            assert!(values.set(UVec3::new(x, 0, 0), if x == 62 { 1.0 } else { 900.0 }));
            assert!(values.set(UVec3::new(x, 1, 0), 1.0));
        }
        assert!(values.set(UVec3::new(1, 2, 0), 0.0));
        dataset.add_field(MsgField::new(
            "labels",
            MsgScalarType::LabelU16,
            vec![MsgFieldLevel::new(values)],
        ))?;
        write_msg(
            &dataset,
            &MsgWriteOptions::default(),
            &mut File::create(&input)?,
        )?;
        run(Args {
            input,
            field: "labels".into(),
            output: output.clone(),
            level: None,
            levels: None,
        })?;

        let manifest: Value = serde_json::from_slice(&fs::read(output)?)?;
        let levels = manifest["levels"].as_array().unwrap();
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[0]["archive"], "labels.msg");
        for (mip, expected_extent, center) in [(1, [33, 2, 1], 0.5), (2, [17, 1, 1], 1.5)] {
            let entry = &levels[mip];
            assert_eq!(entry["extent"], serde_json::json!(expected_extent));
            let mapped =
                MappedMsgArchive::open(directory.path().join(entry["archive"].as_str().unwrap()))?;
            let preview = mapped.view()?;
            let expected_center =
                geometry.point_position_to_world(origin, scale, DVec3::new(center, center, 0.0));
            assert!(
                preview
                    .geometry()
                    .point_to_world(IVec3::ZERO, DVec3::ONE, UVec3::ZERO)
                    .abs_diff_eq(expected_center, 1e-10)
            );
            assert_eq!(preview.simulation_time(), 1.25);
            let field = preview.field("labels").unwrap();
            let level = field.level(0)?;
            assert_eq!(
                level.get(UVec3::new(0, (2 / (1 << mip)) as u32, 0))?,
                Some(0.0)
            );
            assert_eq!(level.get(UVec3::new(1, 0, 0))?, None);
            assert_eq!(level.get(UVec3::new(64 >> mip, 0, 0))?, Some(1.0));

            let index = fs::read(
                directory
                    .path()
                    .join(entry["label_presence"].as_str().unwrap()),
            )?;
            assert_eq!(&index[..8], b"MSGLBL1\0");
            let end = index.len() - 8;
            let records = u64::from_le_bytes(index[end..].try_into()?) as usize;
            assert_eq!(records, if mip == 1 { 2 } else { 1 });
            for record in index[end - records * 24..end].chunks_exact(24) {
                let offset = u64::from_le_bytes(record[12..20].try_into()?) as usize;
                let count = u32::from_le_bytes(record[20..24].try_into()?) as usize;
                let labels: Vec<_> = index[offset..offset + count * 2]
                    .chunks_exact(2)
                    .map(|word| u16::from_le_bytes([word[0], word[1]]))
                    .collect();
                assert!(labels.contains(&900));
            }
        }
        Ok(())
    }

    #[test]
    fn float_pyramid_keeps_source_extrema_and_isosurfaces_across_chunk_seams() -> Result<()> {
        use multires::{IsosurfaceOptions, MsgNormalization, Surface, isosurface_archive};

        let directory = tempfile::tempdir()?;
        let extent = UVec3::new(129, 5, 5);
        for scalar_type in [MsgScalarType::F32, MsgScalarType::F64] {
            let input = directory.path().join(format!("{scalar_type:?}.msg"));
            let output = input.with_extension("json");
            let mut dataset = MsgDataset::new(
                0.5,
                MsgGeometry::point_centered(DMat4::IDENTITY)?,
                vec![MsgLevel {
                    index_origin: IVec3::ZERO,
                    point_extent: extent,
                    scale: DVec3::ONE,
                    refinement_ratio_from_coarse: None,
                }],
            )?;
            let mut values = MsgScalarGrid::new(extent, scalar_type);
            for z in 0..extent.z {
                for y in 0..extent.y {
                    for x in 0..extent.x {
                        if x < 2 && y < 2 && z < 2 {
                            continue;
                        }
                        let value = match (x, y, z) {
                            (63, 0, 0) => 1.0,
                            (64.., _, _) => 0.75,
                            _ => 0.125,
                        };
                        assert!(values.set(UVec3::new(x, y, z), value));
                    }
                }
            }
            let mut field = MsgField::new("density", scalar_type, vec![MsgFieldLevel::new(values)]);
            let normalization = MsgNormalization {
                min: -200.0,
                max: 800.0,
            };
            field.set_normalization(Some(normalization));
            dataset.add_field(field)?;
            write_msg(
                &dataset,
                &MsgWriteOptions::default(),
                &mut File::create(&input)?,
            )?;
            run(Args {
                input,
                field: "density".into(),
                output: output.clone(),
                level: None,
                levels: NonZeroUsize::new(2),
            })?;

            let manifest: Value = serde_json::from_slice(&fs::read(output)?)?;
            assert_eq!(
                manifest["scalar_type"],
                format!("{scalar_type:?}").to_lowercase()
            );
            for mip in 1..=2 {
                let entry = &manifest["levels"][mip];
                let index = fs::read(
                    directory
                        .path()
                        .join(entry["scalar_ranges"].as_str().unwrap()),
                )?;
                assert_eq!(&index[..8], b"MSGRNG1\0");
                assert_eq!((index.len() - 8) / 28, if mip == 1 { 3 } else { 2 });
                assert_eq!(f64::from_le_bytes(index[20..28].try_into()?), 0.125);
                assert_eq!(f64::from_le_bytes(index[28..36].try_into()?), 1.0);
                let mapped = MappedMsgArchive::open(
                    directory.path().join(entry["archive"].as_str().unwrap()),
                )?;
                let preview = mapped.view()?;
                let field = preview.field("density").unwrap();
                assert_eq!(field.scalar_type(), scalar_type);
                assert_eq!(field.normalization(), Some(normalization));
                let level = field.level(0)?;
                if mip == 1 {
                    assert_eq!(level.get(UVec3::ZERO)?, None);
                    assert_eq!(level.get(UVec3::new(31, 0, 0))?, Some(0.234375));
                    assert!(level.is_active_cube(UVec3::new(31, 0, 0)));
                    assert!(
                        level
                            .value_ranges()
                            .any(|range| range.chunk_origin == UVec3::ZERO && range.max == 0.75)
                    );
                }
                let (mesh, _) = isosurface_archive(
                    &preview,
                    IsosurfaceOptions {
                        surface: Surface {
                            field: "density".into(),
                            value: 0.5,
                        },
                        ..Default::default()
                    },
                )?;
                assert!(!mesh.indices.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn mean_of_finite_extreme_values_stays_finite() {
        let samples = [f64::MAX, f64::MAX, -f64::MAX];
        let range = SampleRange {
            min: -f64::MAX,
            max: f64::MAX,
        };
        let expected = f64::MAX / 3.0;
        assert!((mean(&samples, range) / expected - 1.0).abs() <= f64::EPSILON);
    }
}
