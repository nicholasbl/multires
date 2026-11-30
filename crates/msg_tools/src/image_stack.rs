use crate::*;
use glam::{DMat4, DVec3, IVec3, UVec3};
use multires::{
    MsgField, MsgFieldLevel, MsgLevel, MsgScalarGrid, MsgScalarType, cell_center_to_point_geometry,
    sparse::Aabb3u,
};
use std::collections::HashSet;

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
            paths.len(),
            extent.x,
            extent.y,
            extent.z,
            scalar_type,
            discarded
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
    if color == image::ColorType::L8 {
        ensure!(
            discard.iter().all(|&value| value <= u16::from(u8::MAX)),
            "discard value exceeds the u8 image pixel range"
        );
    }
    let scalar_type = match mode {
        ImageStackMode::Label => label_type,
        ImageStackMode::Intensity => MsgScalarType::F32,
    };
    let extent = UVec3::new(width, height, depth);
    let mut grid = MsgScalarGrid::new(extent, scalar_type);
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
        let z = u32::try_from(z)?;
        let aabb = Aabb3u::new(UVec3::new(0, 0, z), UVec3::new(width, height, z + 1));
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

fn discard_values(values: &mut MsgScalarGrid, discard: &[u16]) -> usize {
    if discard.is_empty() {
        return 0;
    }
    let discard = discard.iter().copied().collect::<HashSet<_>>();
    let mut positions = Vec::new();
    let bounds = values.bounds();
    for z in 0..bounds.z {
        for y in 0..bounds.y {
            for x in 0..bounds.x {
                let position = UVec3::new(x, y, z);
                if values
                    .get(position)
                    .is_some_and(|value| discard.contains(&(value as u16)))
                {
                    positions.push(position);
                }
            }
        }
    }
    for &position in &positions {
        values.clear(position);
    }
    positions.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, ImageBuffer, Luma};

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
