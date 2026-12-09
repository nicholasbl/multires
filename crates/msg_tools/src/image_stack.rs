use crate::*;
use glam::{DMat4, DVec3, IVec3, UVec3};
use multires::{
    MsgField, MsgFieldLevel, MsgLevel, MsgScalarGrid, MsgScalarType, cell_center_to_point_geometry,
    sparse::Aabb3u,
};
use std::{collections::HashSet, io::BufReader};
use tiff::{
    ColorType,
    decoder::{Decoder, DecodingResult},
    tags::{SampleFormat, Tag},
};

pub(crate) fn import_from_image_stack(resolved: &Resolved) -> Result<(MsgDataset, String)> {
    ensure!(
        resolved.cli_fields.is_empty(),
        "--field is not used for image-stack input; configure [source.image-stack].field"
    );
    ensure!(
        !resolved.cli_replace_invalid,
        "--amrex-replace-invalid cannot be used for image-stack input"
    );
    let defaults = ImageStackSourceConfig::default();
    let options = resolved
        .config
        .source
        .image_stack
        .as_ref()
        .unwrap_or(&defaults);
    let field_name = options.field.as_deref().unwrap_or(match options.mode {
        ImageStackMode::Label => "labels",
        ImageStackMode::Intensity => "intensity",
    });
    let paths = collect_candidates(&resolved.input)?;
    let (values, discarded) = read_stack(&paths, options.mode, &options.discard)?;
    let extent = values.bounds();

    let geometry = cell_center_to_point_geometry(DMat4::IDENTITY)
        .context("constructing cell-centered image-stack geometry")?;
    let level = MsgLevel {
        index_origin: IVec3::ZERO,
        point_extent: extent,
        scale: DVec3::from_array(options.spacing),
        refinement_ratio_from_coarse: None,
    };
    let mut dataset =
        MsgDataset::new(0.0, geometry, vec![level]).context("creating image-stack dataset")?;
    let scalar_type = values.scalar_type();
    dataset
        .add_field(MsgField::new(
            field_name,
            scalar_type,
            vec![MsgFieldLevel::new(values)],
        ))
        .with_context(|| format!("adding image-stack field {field_name:?}"))?;
    Ok((
        dataset,
        format!(
            "image-stack import: {} slices, extent {}x{}x{}, {:?}, {} discarded voxels",
            extent.z, extent.x, extent.y, extent.z, scalar_type, discarded
        ),
    ))
}

fn collect_candidates(pattern: &Path) -> Result<Vec<PathBuf>> {
    let filename = pattern
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| {
            format!(
                "image-stack pattern {} needs a valid UTF-8 filename",
                pattern.display()
            )
        })?;
    let matcher = wildmatch::WildMatch::new(filename);
    let directory = pattern
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let entries = fs::read_dir(directory).with_context(|| {
        format!(
            "opening image-stack directory {} for pattern {}",
            directory.display(),
            pattern.display()
        )
    })?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "reading an entry in image-stack directory {} for pattern {}",
                directory.display(),
                pattern.display()
            )
        })?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| matcher.matches(name))
        {
            paths.push(entry.path());
        }
    }
    ensure!(
        !paths.is_empty(),
        "image-stack pattern {} matched no files in {}",
        pattern.display(),
        directory.display()
    );

    paths.sort_by_key(|path| {
        let key: String = path
            .file_prefix()
            .unwrap_or_default()
            .to_str()
            .unwrap()
            .chars()
            .filter(|x| x.is_ascii_digit())
            .collect();

        let key = key.trim().trim_start_matches(|p: char| p == '0');

        (key.parse::<u64>().unwrap_or_default(), path.clone())
    });

    Ok(paths)
}

fn read_stack(
    paths: &[PathBuf],
    mode: ImageStackMode,
    discard: &[u16],
) -> Result<(MsgScalarGrid, usize)> {
    let first_path = paths.first().context("obtaining first image")?;
    if paths.len() == 1 && (extension_is(first_path, "tif") || extension_is(first_path, "tiff")) {
        return read_tiff_volume(first_path, mode, discard);
    }
    let first = image::open(first_path)
        .with_context(|| format!("reading image-stack slice {}", first_path.display()))?;
    let width = first.width();
    let height = first.height();
    let depth = u32::try_from(paths.len()).context("image-stack depth exceeds u32")?;
    let color = first.color();
    let label_type = match color {
        image::ColorType::L8 => MsgScalarType::LabelU8,
        image::ColorType::L16 => MsgScalarType::LabelU16,
        color => bail!(
            "image-stack slice {} has color type {color:?}; expected single-channel L8 or L16",
            first_path.display()
        ),
    };
    let mut grid = new_image_grid(UVec3::new(width, height, depth), label_type, mode, discard)?;
    for (z, path) in paths.iter().enumerate() {
        let image = image::open(path)
            .with_context(|| format!("reading image-stack slice {}", path.display()))?;
        ensure!(
            image.width() == width && image.height() == height,
            "image-stack slice {} is {}x{}; expected {width}x{height} to match {}",
            path.display(),
            image.width(),
            image.height(),
            first_path.display()
        );
        ensure!(
            image.color() == color,
            "image-stack slice {} has color type {:?}; expected {color:?} to match {}",
            path.display(),
            image.color(),
            first_path.display()
        );
        let aabb = slice_bounds(width, height, u32::try_from(z)?);
        match image {
            image::DynamicImage::ImageLuma8(image) => grid.write_u8_values(aabb, image.as_raw()),
            image::DynamicImage::ImageLuma16(image) => grid.write_u16_values(aabb, image.as_raw()),
            _ => unreachable!(),
        }
        .map_err(|error| anyhow::anyhow!("writing image slice {}: {error:?}", path.display()))?;
    }
    let discarded = discard_values(&mut grid, discard);
    Ok((grid, discarded))
}

fn new_image_grid(
    extent: UVec3,
    label_type: MsgScalarType,
    mode: ImageStackMode,
    discard: &[u16],
) -> Result<MsgScalarGrid> {
    if label_type == MsgScalarType::LabelU8 {
        ensure!(
            discard.iter().all(|&value| value <= u16::from(u8::MAX)),
            "discard value exceeds the u8 image pixel range"
        );
    }
    let scalar_type = match mode {
        ImageStackMode::Label => label_type,
        ImageStackMode::Intensity => MsgScalarType::F32,
    };
    Ok(MsgScalarGrid::new(extent, scalar_type))
}

fn slice_bounds(width: u32, height: u32, z: u32) -> Aabb3u {
    Aabb3u::new(UVec3::new(0, 0, z), UVec3::new(width, height, z + 1))
}

fn read_tiff_volume(
    path: &Path,
    mode: ImageStackMode,
    discard: &[u16],
) -> Result<(MsgScalarGrid, usize)> {
    let mut decoder = Decoder::new(BufReader::new(File::open(path)?))
        .with_context(|| format!("opening TIFF {}", path.display()))?;
    let (width, height) = decoder.dimensions()?;
    let color = decoder.colortype()?;
    let label_type = match color {
        ColorType::Gray(8) => MsgScalarType::LabelU8,
        ColorType::Gray(16) => MsgScalarType::LabelU16,
        _ => bail!(
            "TIFF {} has color type {color:?}; expected 8-bit or 16-bit grayscale",
            path.display()
        ),
    };
    let sample_format = tiff_sample_format(&mut decoder)?;

    // Count and validate directories before allocating the grid. Pixel data is read one page at a time.
    let mut depth = 1u32;
    while decoder.more_images() {
        decoder
            .next_image()
            .with_context(|| format!("opening TIFF page {depth} in {}", path.display()))?;
        let dimensions = decoder.dimensions()?;
        let page_color = decoder.colortype()?;
        let page_format = tiff_sample_format(&mut decoder)?;
        ensure!(
            dimensions == (width, height) && page_color == color && page_format == sample_format,
            "TIFF page {depth} in {} has layout {dimensions:?}, {page_color:?}, {page_format:?}; expected ({width}, {height}), {color:?}, {sample_format:?}",
            path.display()
        );
        depth = depth.checked_add(1).context("TIFF depth exceeds u32")?;
    }

    let mut grid = new_image_grid(UVec3::new(width, height, depth), label_type, mode, discard)?;
    for z in 0..depth {
        let page_context = || format!("reading TIFF page {z} in {}", path.display());
        decoder
            .seek_to_image(z as usize)
            .with_context(page_context)?;
        let aabb = slice_bounds(width, height, z);
        match decoder.read_image().with_context(page_context)? {
            DecodingResult::U8(values) => grid.write_u8_values(aabb, &values),
            DecodingResult::U16(values) => grid.write_u16_values(aabb, &values),
            DecodingResult::I16(values) => {
                ensure!(
                    values.iter().all(|&value| value >= 0),
                    "TIFF page {z} in {} contains negative samples; expected nonnegative image values",
                    path.display()
                );
                grid.write_u16_values(aabb, bytemuck::cast_slice(&values))
            }
            _ => bail!(
                "TIFF page {z} in {} has an unsupported sample format {sample_format:?}; expected unsigned 8-bit, unsigned 16-bit, or nonnegative signed 16-bit samples",
                path.display()
            ),
        }
        .map_err(|error| anyhow::anyhow!("writing TIFF page {z} in {}: {error:?}", path.display()))?;
    }
    let discarded = discard_values(&mut grid, discard);
    Ok((grid, discarded))
}

fn tiff_sample_format(
    decoder: &mut Decoder<impl std::io::Read + std::io::Seek>,
) -> Result<SampleFormat> {
    Ok(decoder
        .find_tag_unsigned::<u16>(Tag::SampleFormat)?
        .map(SampleFormat::from_u16_exhaustive)
        .unwrap_or(SampleFormat::Uint))
}

fn discard_values(values: &mut MsgScalarGrid, discard: &[u16]) -> usize {
    if discard.is_empty() {
        return 0;
    }
    let discard = discard.iter().copied().collect::<HashSet<_>>();
    let mut discarded = 0;
    let bounds = values.bounds();
    for z in 0..bounds.z {
        for y in 0..bounds.y {
            for x in 0..bounds.x {
                let position = UVec3::new(x, y, z);
                if values
                    .get(position)
                    .is_some_and(|value| discard.contains(&(value as u16)))
                {
                    values.clear(position);
                    discarded += 1;
                }
            }
        }
    }
    discarded
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, ImageBuffer, Luma};
    use tiff::encoder::{
        TiffEncoder,
        colortype::{Gray8, GrayI16},
    };

    fn create_test_directory() -> Result<PathBuf> {
        let directory = std::env::temp_dir().join(format!(
            "msg-image-stack-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&directory)?;
        Ok(directory)
    }

    #[test]
    fn resolves_bare_patterns_and_reports_missing_paths() -> Result<()> {
        // Cargo runs unit tests from the package directory.
        assert_eq!(
            collect_candidates(Path::new("Cargo.toml"))?,
            [PathBuf::from("./Cargo.toml")]
        );

        let directory = create_test_directory()?;
        let missing_directory = directory.join("missing");
        let pattern = missing_directory.join("slice-*.png");
        let error = collect_candidates(&pattern).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "opening image-stack directory {} for pattern {}",
                missing_directory.display(),
                pattern.display()
            )
        );
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::NotFound
        );

        let pattern = directory.join("slice-*.png");
        let error = collect_candidates(&pattern).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "image-stack pattern {} matched no files in {}",
                pattern.display(),
                directory.display()
            )
        );
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[test]
    fn reads_sorted_l8_stack_and_discards_explicit_values() -> Result<()> {
        let directory = create_test_directory()?;
        for (number, pixels) in [(2, [3, 0]), (1, [1, 2])] {
            let mut image = GrayImage::new(2, 1);
            for (x, value) in pixels.into_iter().enumerate() {
                image.put_pixel(x as u32, 0, Luma([value]));
            }
            image.save(directory.join(format!("slice-{number}.png")))?;
        }

        let paths = collect_candidates(&directory.join("slice-*.png"))?;
        let (values, discarded) = read_stack(&paths, ImageStackMode::Label, &[0])?;
        assert_eq!(values.bounds(), UVec3::new(2, 1, 2));
        assert_eq!(values.scalar_type(), MsgScalarType::LabelU8);
        assert_eq!(values.get(UVec3::new(0, 0, 0)), Some(1.0));
        assert_eq!(values.get(UVec3::new(0, 0, 1)), Some(3.0));
        assert_eq!(discarded, 1);
        assert_eq!(values.get(UVec3::new(1, 0, 1)), None);

        let (values, discarded) = read_stack(&paths, ImageStackMode::Intensity, &[2])?;
        assert_eq!(values.scalar_type(), MsgScalarType::F32);
        assert_eq!(values.get(UVec3::new(0, 0, 0)), Some(1.0));
        assert_eq!(values.get(UVec3::new(1, 0, 0)), None);
        assert_eq!(values.get(UVec3::new(1, 0, 1)), Some(0.0));
        assert_eq!(discarded, 1);
        assert!(read_stack(&paths, ImageStackMode::Intensity, &[256]).is_err());
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }

    #[test]
    fn round_trips_tiff_pages_in_z_order() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("segmentation.tiff");
        let mut encoder = TiffEncoder::new(File::create(&path)?)?;
        encoder.write_image::<GrayI16>(2, 2, &[0, 255, 510, 1])?;
        encoder.write_image::<GrayI16>(2, 2, &[2, 3, 4, 5])?;
        drop(encoder);

        let resolved = Resolved::resolve(Cli::try_parse_from([
            Path::new("msg-convert"),
            &path,
            &directory.path().join("segmentation.msg"),
        ])?)?;
        let (dataset, description) = import_from_image_stack(&resolved)?;
        assert!(description.contains("2 slices, extent 2x2x2"));

        let mut bytes = Vec::new();
        write_msg(&dataset, &MsgWriteOptions::default(), &mut bytes)?;
        let archive = multires::view_msg(&bytes)?;
        let field = archive.field("labels").unwrap();
        assert_eq!(field.scalar_type(), MsgScalarType::LabelU16);
        let level = field.level(0)?;
        assert_eq!(level.get(UVec3::ZERO)?, Some(0.0));
        assert_eq!(level.get(UVec3::Y)?, Some(510.0));
        assert_eq!(level.get(UVec3::Z)?, Some(2.0));
        assert_eq!(level.get(UVec3::ONE)?, Some(5.0));

        let (values, discarded) = read_stack(&[path], ImageStackMode::Label, &[0])?;
        assert_eq!(discarded, 1);
        assert_eq!(values.get(UVec3::ZERO), None);
        assert_eq!(values.get(UVec3::Z), Some(2.0));
        Ok(())
    }

    #[test]
    fn rejects_inconsistent_tiff_pages_and_negative_labels() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("mixed.tif");
        let mut encoder = TiffEncoder::new(File::create(&path)?)?;
        encoder.write_image::<Gray8>(2, 1, &[1, 2])?;
        encoder.write_image::<Gray8>(1, 1, &[3])?;
        drop(encoder);
        let error = read_stack(&[path], ImageStackMode::Label, &[]).unwrap_err();
        assert!(error.to_string().contains("TIFF page 1"));
        assert!(error.to_string().contains("expected (2, 1)"));

        let path = directory.path().join("negative.tif");
        let mut encoder = TiffEncoder::new(File::create(&path)?)?;
        encoder.write_image::<GrayI16>(1, 1, &[-1])?;
        drop(encoder);
        let error = read_stack(&[path], ImageStackMode::Label, &[]).unwrap_err();
        assert!(error.to_string().contains("contains negative samples"));
        Ok(())
    }

    #[test]
    fn round_trips_l16_intensities_with_example_encoding() -> Result<()> {
        let directory = create_test_directory()?;
        let image = ImageBuffer::<Luma<u16>, _>::from_raw(3, 1, vec![0, 4096, 65535]).unwrap();
        image.save(directory.join("intensity-1.png"))?;

        let mut config: Config =
            toml::from_str(include_str!("../examples/image-stack-intensity.toml"))?;
        let options = config.source.image_stack.as_mut().unwrap();
        options.field = None;
        options.discard = vec![4096];
        let resolved = Resolved {
            input: directory.join("intensity-*.png"),
            output: directory.join("intensity.msg"),
            input_format: InputFormat::ImageStack,
            config,
            cli_fields: Vec::new(),
            cli_replace_invalid: false,
        };
        let (dataset, _) = import_from_image_stack(&resolved)?;
        let codecs = codec_policies(&dataset, &resolved.config)?;
        let mut bytes = Vec::new();
        write_msg(&dataset, &MsgWriteOptions { codecs }, &mut bytes)?;

        let archive = multires::view_msg(&bytes)?;
        let field = archive.field("intensity").unwrap();
        assert_eq!(field.scalar_type(), MsgScalarType::F32);
        let level = field.level(0)?;
        assert_eq!(level.get(UVec3::ZERO)?, Some(0.0));
        assert_eq!(level.get(UVec3::X)?, None);
        assert_eq!(level.get(UVec3::new(2, 0, 0))?, Some(65535.0));
        assert_eq!(archive.geometry().sample_offset(), DVec3::splat(0.5));
        assert_eq!(archive.levels().next().unwrap().scale, [0.7, 0.7, 1.25]);

        std::fs::remove_dir_all(directory)?;
        Ok(())
    }
}
