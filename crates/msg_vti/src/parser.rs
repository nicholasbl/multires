use std::{
    borrow::Cow,
    collections::HashSet,
    error::Error,
    path::Path,
    str::FromStr,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use glam::{DMat4, DVec3, IVec3, UVec3};
use multires::{
    MsgDataset, MsgField, MsgFieldLevel, MsgGeometry, MsgLevel, MsgScalarGrid, MsgScalarType,
    sparse::Aabb3u,
};
use rayon::prelude::*;
use roxmltree::Node;

/// VTI importer policy.
///
/// Imports uncompressed, inline-base64 or raw-appended `Float32` and `Float64`
/// PointData, and translates byte-valued `vtkValidPointMask` PointData to
/// an unsigned byte label field. Where the mask is zero, other PointData
/// fields have no sample, even when the mask field is excluded from output.
/// Multi-component arrays are decomposed into scalar fields with component
/// suffixes such as `_x`, `_y`, and `_z`.
#[derive(Debug, Clone, Default)]
pub struct VtiImportOptions {
    /// Exact PointData array names to import. Empty means all supported arrays.
    pub fields: Vec<String>,
    /// Add a Float64 `<name>_magnitude` field for each imported multi-component array.
    pub vector_magnitude: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct VtiImportTimings {
    pub mmap: Duration,
    pub parse_utf8: Duration,
    pub parse_document: Duration,
}

struct Timer(Instant);

impl Timer {
    fn new() -> Self {
        Self(Instant::now())
    }

    fn timestamp(&mut self) -> Duration {
        let elapsed = self.0.elapsed();
        self.0 = Instant::now();
        elapsed
    }
}

/// Read one VTK ImageData (`.vti`) timestep into an owned MSG dataset.
pub fn import_vti(
    path: impl AsRef<Path>,
    options: &VtiImportOptions,
) -> Result<(MsgDataset, VtiImportTimings)> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening VTI file {}", path.display()))?;
    let mut timer = Timer::new();

    // SAFETY: The mapping is read-only and remains alive for the XML document's lifetime.
    let mmap = unsafe { memmap2::Mmap::map(&file).context("memory-mapping VTI XML")? };
    let mmap_time = timer.timestamp();
    let raw_appended = raw_appended_source(&mmap, false)?;
    let (dataset, utf8_time, parse_time) = if let Some(raw) = raw_appended {
        let utf8_time = timer.timestamp();
        let document = roxmltree::Document::parse(&raw.metadata)
            .context("parsing raw-appended VTI metadata")?;
        let parse_time = timer.timestamp();
        let dataset = parse_root(document.root_element(), options, Some(raw.data))?;
        (dataset, utf8_time, parse_time)
    } else {
        match std::str::from_utf8(&mmap) {
            Ok(source) => {
                let utf8_time = timer.timestamp();
                let document = roxmltree::Document::parse(source).context("parsing VTI XML")?;
                let parse_time = timer.timestamp();
                let dataset = parse_root(document.root_element(), options, None)?;
                (dataset, utf8_time, parse_time)
            }
            Err(utf8_error) => {
                let raw = raw_appended_source(&mmap, true)?
                    .with_context(|| format!("VTI XML is not UTF-8: {utf8_error}"))?;
                let utf8_time = timer.timestamp();
                let document = roxmltree::Document::parse(&raw.metadata)
                    .context("parsing raw-appended VTI metadata")?;
                let parse_time = timer.timestamp();
                let dataset = parse_root(document.root_element(), options, Some(raw.data))?;
                (dataset, utf8_time, parse_time)
            }
        }
    };
    Ok((
        dataset,
        VtiImportTimings {
            mmap: mmap_time,
            parse_utf8: utf8_time,
            parse_document: parse_time,
        },
    ))
}

struct RawAppendedSource<'a> {
    metadata: String,
    data: &'a [u8],
}

fn raw_appended_source(
    source: &[u8],
    search_entire_file: bool,
) -> Result<Option<RawAppendedSource<'_>>> {
    const PREFIX_SCAN_LIMIT: usize = 16 * 1024 * 1024;
    let search_end = if search_entire_file {
        source.len()
    } else {
        source.len().min(PREFIX_SCAN_LIMIT)
    };
    let Some(tag_start) = memchr::memmem::find(&source[..search_end], b"<AppendedData") else {
        return Ok(None);
    };
    let relative_tag_end = memchr::memchr(b'>', &source[tag_start..])
        .context("VTI AppendedData opening tag is not terminated")?;
    let tag_end = tag_start + relative_tag_end;
    let opening_tag = std::str::from_utf8(&source[tag_start..=tag_end])
        .context("VTI AppendedData opening tag is not UTF-8")?;
    let wrapper = format!("<Root>{opening_tag}</AppendedData></Root>");
    let tag_document =
        roxmltree::Document::parse(&wrapper).context("parsing VTI AppendedData opening tag")?;
    let appended_node = tag_document
        .root_element()
        .first_element_child()
        .context("reading VTI AppendedData opening tag")?;
    if appended_node.attribute("encoding") != Some("raw") {
        return Ok(None);
    }

    let marker = source[tag_end + 1..]
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .map(|offset| tag_end + 1 + offset)
        .context("raw VTI AppendedData has no '_' marker")?;
    ensure!(
        source[marker] == b'_',
        "raw VTI AppendedData does not begin with the required '_' marker"
    );

    // Raw appended bytes can violate XML and UTF-8. Parse only the metadata
    // prefix, closing the already-open elements synthetically.
    let metadata_prefix = std::str::from_utf8(&source[..=tag_end])
        .context("raw-appended VTI metadata is not UTF-8")?;
    let mut metadata = String::with_capacity(metadata_prefix.len() + 32);
    metadata.push_str(metadata_prefix);
    metadata.push_str("</AppendedData></VTKFile>");
    Ok(Some(RawAppendedSource {
        metadata,
        data: &source[marker + 1..],
    }))
}

#[cfg(test)]
fn parse_vti_bytes(source: &[u8], options: &VtiImportOptions) -> Result<MsgDataset> {
    if let Some(raw) = raw_appended_source(source, false)? {
        let document = roxmltree::Document::parse(&raw.metadata)?;
        parse_root(document.root_element(), options, Some(raw.data))
    } else {
        match std::str::from_utf8(source) {
            Ok(source) => {
                let document = roxmltree::Document::parse(source)?;
                parse_root(document.root_element(), options, None)
            }
            Err(utf8_error) => {
                let raw = raw_appended_source(source, true)?
                    .with_context(|| format!("VTI XML is not UTF-8: {utf8_error}"))?;
                let document = roxmltree::Document::parse(&raw.metadata)?;
                parse_root(document.root_element(), options, Some(raw.data))
            }
        }
    }
}

#[derive(Clone, Copy)]
enum HeaderType {
    U32,
    U64,
}

impl HeaderType {
    fn size(self) -> usize {
        match self {
            Self::U32 => 4,
            Self::U64 => 8,
        }
    }

    fn payload_size(self, bytes: &[u8]) -> Result<usize> {
        let value = match self {
            Self::U32 => u64::from(u32::from_le_bytes(bytes.try_into()?)),
            Self::U64 => u64::from_le_bytes(bytes.try_into()?),
        };
        usize::try_from(value).context("VTI binary payload does not fit in memory")
    }
}

impl FromStr for HeaderType {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "UInt32" => Ok(Self::U32),
            "UInt64" => Ok(Self::U64),
            other => bail!("unsupported VTI header_type {other:?}"),
        }
    }
}

struct ParseContext<'a> {
    header: HeaderType,
    appended: Option<&'a [u8]>,
}

const VALID_POINT_MASK: &str = "vtkValidPointMask";

fn parse_root(
    node: Node<'_, '_>,
    options: &VtiImportOptions,
    appended: Option<&[u8]>,
) -> Result<MsgDataset> {
    ensure!(
        node.has_tag_name("VTKFile"),
        "VTI root element is not VTKFile"
    );
    check_required_attribute(node, "type", "ImageData")?;
    check_required_attribute(node, "byte_order", "LittleEndian")?;
    ensure!(
        node.attribute("compressor").is_none(),
        "compressed VTI data is not supported"
    );

    let header = node.attribute("header_type").unwrap_or("UInt32").parse()?;
    let image_data = node
        .children()
        .find(|child| child.has_tag_name("ImageData"))
        .context("VTI file has no ImageData element")?;
    parse_image_data(image_data, ParseContext { header, appended }, options)
}

fn parse_image_data(
    node: Node<'_, '_>,
    ctx: ParseContext<'_>,
    options: &VtiImportOptions,
) -> Result<MsgDataset> {
    let whole_extent = parse_extent(required_attribute(node, "WholeExtent")?)?;
    let point_extent = extent_size(whole_extent)?;
    let point_count = point_count(point_extent)?;
    let origin = parse_fixed_list::<f64, 3>(required_attribute(node, "Origin")?)?;
    let spacing = parse_fixed_list::<f64, 3>(required_attribute(node, "Spacing")?)?;
    let direction = node
        .attribute("Direction")
        .map(parse_fixed_list::<f64, 9>)
        .transpose()?
        .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    let pieces = node
        .children()
        .filter(|child| child.has_tag_name("Piece"))
        .collect::<Vec<_>>();
    ensure!(!pieces.is_empty(), "VTI ImageData has no Piece element");
    ensure!(
        pieces.len() == 1,
        "multi-piece VTI files are not supported (found {} pieces)",
        pieces.len()
    );
    let piece_extent = parse_extent(required_attribute(pieces[0], "Extent")?)?;
    ensure!(
        piece_extent == whole_extent,
        "the VTI Piece extent does not match WholeExtent"
    );

    let geometry = MsgGeometry::point_centered(grid_to_world(origin, direction))
        .context("building MSG geometry from VTI Origin and Direction")?;
    let level = MsgLevel {
        index_origin: IVec3::new(whole_extent[0], whole_extent[2], whole_extent[4]),
        point_extent,
        scale: DVec3::from_array(spacing),
        refinement_ratio_from_coarse: None,
    };
    let time = parse_time(node, &ctx)?.unwrap_or(0.0);
    let mut dataset =
        MsgDataset::new(time, geometry, vec![level]).context("building MSG dataset metadata")?;

    let requested = options
        .fields
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    ensure!(
        requested.len() == options.fields.len(),
        "VTI field selection contains duplicate names"
    );
    let mut found = HashSet::new();

    let arrays = pieces[0]
        .children()
        .filter(|child| child.has_tag_name("PointData"))
        .flat_map(|point_data| point_data.children())
        .filter(|child| child.has_tag_name("DataArray"))
        .collect::<Vec<_>>();
    let mut mask_nodes = arrays
        .iter()
        .copied()
        .filter(|array| array.attribute("Name") == Some(VALID_POINT_MASK));
    let mask = mask_nodes
        .next()
        .map(|node| parse_data_array(node, &ctx, Some(point_count)))
        .transpose()
        .context("reading VTI vtkValidPointMask")?;
    ensure!(
        mask_nodes.next().is_none(),
        "duplicate VTI vtkValidPointMask"
    );
    let validity = mask.as_ref().map(DataArray::payload);

    for array_node in arrays {
        let name = required_attribute(array_node, "Name")?;
        if !requested.is_empty() && !requested.contains(name) {
            continue;
        }
        found.insert(name);
        let decoded;
        let array = match &mask {
            Some(mask) if name == VALID_POINT_MASK => mask,
            _ => {
                decoded = parse_data_array(array_node, &ctx, Some(point_count))
                    .with_context(|| format!("reading VTI PointData array {name:?}"))?;
                &decoded
            }
        };
        for field in convert_data_array(array, point_extent, validity, options.vector_magnitude)? {
            dataset
                .add_field(field)
                .context("adding decomposed VTI field to MSG dataset")?;
        }
    }

    let missing = requested
        .iter()
        .filter(|name| !found.contains(**name))
        .copied()
        .collect::<Vec<_>>();
    ensure!(
        missing.is_empty(),
        "requested VTI fields were not found: {missing:?}"
    );
    Ok(dataset)
}

fn parse_time(node: Node<'_, '_>, ctx: &ParseContext<'_>) -> Result<Option<f64>> {
    for field_data in node
        .children()
        .filter(|child| child.has_tag_name("FieldData"))
    {
        for array_node in field_data
            .children()
            .filter(|child| child.has_tag_name("DataArray"))
        {
            if array_node.attribute("Name") != Some("TimeValue") {
                continue;
            }
            let array =
                parse_data_array(array_node, ctx, Some(1)).context("reading VTI TimeValue")?;
            ensure!(array.component_count == 1, "VTI TimeValue is not scalar");
            let value = match array.ty {
                DataArrayType::F32 => f64::from(array.f32_values()?[0]),
                DataArrayType::F64 => array.f64_values()?[0],
                DataArrayType::ValidPointMask => bail!("VTI TimeValue must be floating-point"),
            };
            ensure!(value.is_finite(), "VTI TimeValue is not finite");
            return Ok(Some(value));
        }
    }
    Ok(None)
}

#[derive(Clone, Copy)]
enum DataArrayType {
    F32,
    F64,
    ValidPointMask,
}

impl DataArrayType {
    fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
            Self::ValidPointMask => 1,
        }
    }

    fn scalar_type(self) -> MsgScalarType {
        match self {
            Self::F32 => MsgScalarType::F32,
            Self::F64 => MsgScalarType::F64,
            Self::ValidPointMask => MsgScalarType::LabelU8,
        }
    }
}

enum DataArrayPayload<'a> {
    Inline {
        storage: Vec<u64>,
        payload_start: usize,
        payload_len: usize,
    },
    Appended(&'a [u8]),
}

impl DataArrayPayload<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Inline {
                storage,
                payload_start,
                payload_len,
            } => &bytemuck::cast_slice(storage)[*payload_start..*payload_start + *payload_len],
            Self::Appended(bytes) => bytes,
        }
    }
}

struct DataArray<'a> {
    name: String,
    ty: DataArrayType,
    component_count: usize,
    payload: DataArrayPayload<'a>,
}

impl DataArray<'_> {
    fn payload(&self) -> &[u8] {
        self.payload.bytes()
    }

    fn f32_values(&self) -> Result<Cow<'_, [f32]>> {
        if cfg!(target_endian = "little")
            && let Ok(values) = bytemuck::try_cast_slice(self.payload())
        {
            return Ok(Cow::Borrowed(values));
        }
        Ok(Cow::Owned(
            self.payload()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect(),
        ))
    }

    fn f64_values(&self) -> Result<Cow<'_, [f64]>> {
        if cfg!(target_endian = "little")
            && let Ok(values) = bytemuck::try_cast_slice(self.payload())
        {
            return Ok(Cow::Borrowed(values));
        }
        Ok(Cow::Owned(
            self.payload()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| f64::from_le_bytes(*bytes))
                .collect(),
        ))
    }
}

fn parse_data_array<'a>(
    node: Node<'_, '_>,
    ctx: &ParseContext<'a>,
    expected_tuple_count: Option<usize>,
) -> Result<DataArray<'a>> {
    let name = required_attribute(node, "Name")?.to_owned();
    let ty = match (name.as_str(), required_attribute(node, "type")?) {
        (VALID_POINT_MASK, "Int8" | "UInt8") => DataArrayType::ValidPointMask,
        (VALID_POINT_MASK, _) => bail!("VTI vtkValidPointMask must use Int8 or UInt8"),
        (_, "Float32") => DataArrayType::F32,
        (_, "Float64") => DataArrayType::F64,
        (_, other) => bail!("unsupported VTI DataArray type {other:?}"),
    };
    let component_count = node
        .attribute("NumberOfComponents")
        .unwrap_or("1")
        .parse::<usize>()
        .context("parsing VTI NumberOfComponents")?;
    ensure!(
        (1..=4).contains(&component_count),
        "VTI arrays must have between one and four components"
    );
    ensure!(
        !matches!(ty, DataArrayType::ValidPointMask) || component_count == 1,
        "VTI vtkValidPointMask must be scalar"
    );
    let expected_len = expected_tuple_count
        .map(|tuple_count| {
            tuple_count
                .checked_mul(component_count)
                .and_then(|count| count.checked_mul(ty.size()))
                .context("VTI DataArray dimensions overflow usize")
        })
        .transpose()?;
    let payload = match required_attribute(node, "format")? {
        "binary" => decode_inline_payload(node, ctx.header)?,
        "appended" => {
            let appended = ctx
                .appended
                .context("VTI appended arrays require raw AppendedData")?;
            let offset = required_attribute(node, "offset")?
                .parse::<usize>()
                .context("parsing VTI appended DataArray offset")?;
            appended_payload(appended, offset, ctx.header)?
        }
        other => bail!("unsupported VTI DataArray format {other:?}"),
    };
    let actual_len = payload.bytes().len();
    ensure!(
        actual_len.is_multiple_of(ty.size()),
        "VTI payload byte count is not divisible by its scalar size"
    );
    if let Some(expected_len) = expected_len {
        ensure!(
            actual_len == expected_len,
            "VTI DataArray has {actual_len} payload bytes; expected {expected_len}"
        );
    }
    if matches!(ty, DataArrayType::ValidPointMask) {
        ensure!(
            payload.bytes().par_iter().all(|&value| value <= 1),
            "VTI vtkValidPointMask must contain only 0 or 1"
        );
    }

    Ok(DataArray {
        name,
        ty,
        component_count,
        payload,
    })
}

fn decode_inline_payload(
    node: Node<'_, '_>,
    header: HeaderType,
) -> Result<DataArrayPayload<'static>> {
    let encoded = node
        .text()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .context("VTI DataArray has no binary content")?;
    // Decode into u64-aligned storage. Padding before a UInt32 header places
    // both Float32 and Float64 payloads on a safe alignment boundary.
    let header_size = header.size();
    let prefix_padding = (8 - header_size) % 8;
    let decoded_capacity = base64::decoded_len_estimate(encoded.len());
    let storage_bytes = prefix_padding
        .checked_add(decoded_capacity)
        .context("VTI DataArray is too large")?;
    let word_count = storage_bytes
        .checked_add(7)
        .context("VTI DataArray is too large")?
        / 8;
    let mut storage = vec![0_u64; word_count];
    let bytes = bytemuck::cast_slice_mut::<u64, u8>(&mut storage);
    let decoded_len = BASE64_STANDARD
        .decode_slice(encoded, &mut bytes[prefix_padding..])
        .context("decoding VTI base64 DataArray")?;
    ensure!(
        decoded_len >= header_size,
        "VTI binary payload has no size header"
    );
    let payload_start = prefix_padding + header_size;
    let declared_len = header.payload_size(&bytes[prefix_padding..payload_start])?;
    let actual_len = decoded_len - header_size;
    ensure!(
        declared_len == actual_len,
        "VTI payload header declares {declared_len} bytes but {actual_len} bytes follow"
    );
    Ok(DataArrayPayload::Inline {
        storage,
        payload_start,
        payload_len: actual_len,
    })
}

fn appended_payload(
    appended: &[u8],
    offset: usize,
    header: HeaderType,
) -> Result<DataArrayPayload<'_>> {
    let header_end = offset
        .checked_add(header.size())
        .context("VTI appended DataArray offset overflow")?;
    let header_bytes = appended
        .get(offset..header_end)
        .context("VTI appended DataArray header is out of bounds")?;
    let payload_len = header.payload_size(header_bytes)?;
    let payload_end = header_end
        .checked_add(payload_len)
        .context("VTI appended DataArray size overflow")?;
    let payload = appended
        .get(header_end..payload_end)
        .context("VTI appended DataArray payload is out of bounds")?;
    Ok(DataArrayPayload::Appended(payload))
}

fn convert_data_array(
    array: &DataArray<'_>,
    extent: UVec3,
    validity: Option<&[u8]>,
    vector_magnitude: bool,
) -> Result<Vec<MsgField>> {
    match array.ty {
        DataArrayType::F32 => convert_float_fields(
            array,
            &array.f32_values()?,
            extent,
            validity,
            vector_magnitude,
            write_f32_values,
        ),
        DataArrayType::F64 => convert_float_fields(
            array,
            &array.f64_values()?,
            extent,
            validity,
            vector_magnitude,
            write_f64_values,
        ),
        DataArrayType::ValidPointMask => {
            let scalar_type = array.ty.scalar_type();
            let mut grid = MsgScalarGrid::new(extent, scalar_type);
            grid.write_u8_values(Aabb3u::full_grid(extent), array.payload())
                .map_err(|error| anyhow::anyhow!("writing VTI vtkValidPointMask: {error:?}"))?;
            Ok(vec![MsgField::new(
                array.name.clone(),
                scalar_type,
                vec![MsgFieldLevel::new(grid)],
            )])
        }
    }
}

fn convert_float_fields<T: Copy + Into<f64> + Send + Sync>(
    array: &DataArray<'_>,
    values: &[T],
    extent: UVec3,
    validity: Option<&[u8]>,
    vector_magnitude: bool,
    write_values: fn(&mut MsgScalarGrid, Aabb3u, &[T]) -> Result<()>,
) -> Result<Vec<MsgField>> {
    let scalar_type = array.ty.scalar_type();
    let is_finite = |&value: &T| value.into().is_finite();
    let component_count = array.component_count;
    if component_count == 1 {
        let level = field_level(
            values,
            extent,
            validity,
            scalar_type,
            is_finite,
            write_values,
        )?;
        return Ok(vec![MsgField::new(
            array.name.clone(),
            scalar_type,
            vec![level],
        )]);
    }

    let mut fields = ["x", "y", "z", "w"][..component_count]
        .par_iter()
        .enumerate()
        .map(|(component, suffix)| {
            let values = values
                .par_iter()
                .skip(component)
                .step_by(component_count)
                .copied()
                .collect::<Vec<_>>();
            let level = field_level(
                &values,
                extent,
                validity,
                scalar_type,
                is_finite,
                write_values,
            )?;
            Ok(MsgField::new(
                format!("{}_{suffix}", array.name),
                scalar_type,
                vec![level],
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    if vector_magnitude {
        let magnitudes = values
            .par_chunks_exact(component_count)
            .map(|tuple| {
                tuple.iter().fold(0.0_f64, |magnitude, &component| {
                    magnitude.hypot(component.into())
                })
            })
            .collect::<Vec<_>>();
        let level = field_level(
            &magnitudes,
            extent,
            validity,
            MsgScalarType::F64,
            |value| value.is_finite(),
            write_f64_values,
        )?;
        fields.push(MsgField::new(
            format!("{}_magnitude", array.name),
            MsgScalarType::F64,
            vec![level],
        ));
    }
    Ok(fields)
}

fn field_level<T: Sync>(
    values: &[T],
    extent: UVec3,
    validity: Option<&[u8]>,
    scalar_type: MsgScalarType,
    is_finite: impl Fn(&T) -> bool + Sync,
    write_values: fn(&mut MsgScalarGrid, Aabb3u, &[T]) -> Result<()>,
) -> Result<MsgFieldLevel> {
    let mut grid = MsgScalarGrid::new(extent, scalar_type);
    let is_present =
        |index: usize, value: &T| validity.is_none_or(|mask| mask[index] == 1) && is_finite(value);
    let missing_indices = || {
        values
            .par_iter()
            .enumerate()
            .filter_map(|(index, value)| (!is_present(index, value)).then_some(index))
    };
    let missing_count = missing_indices().count();
    if missing_count <= sparse_clear_threshold(values.len()) {
        write_values(&mut grid, Aabb3u::full_grid(extent), values)?;
        if missing_count > 0 {
            for index in missing_indices().collect::<Vec<_>>() {
                grid.clear(linear_point(index, extent));
            }
        }
    } else {
        for span in present_spans(values, extent, is_present) {
            write_values(&mut grid, span.aabb, &values[span.range])?;
        }
    }
    Ok(MsgFieldLevel::new(grid))
}

// Sparse clear is cheap when missing samples are exceptional. Above this
// density, writing only runs of present samples avoids allocating empty chunks.
fn sparse_clear_threshold(value_count: usize) -> usize {
    value_count / 16
}

#[derive(Debug)]
struct PresentSpan {
    range: std::ops::Range<usize>,
    aabb: Aabb3u,
}

fn present_spans<T: Sync>(
    values: &[T],
    extent: UVec3,
    is_present: impl Fn(usize, &T) -> bool + Sync,
) -> Vec<PresentSpan> {
    let nx = extent.x as usize;
    let ny = extent.y as usize;
    values
        .par_chunks(nx)
        .enumerate()
        .flat_map_iter(|(row_index, row)| {
            let y = (row_index % ny) as u32;
            let z = (row_index / ny) as u32;
            let row_start = row_index * nx;
            let is_present = |x| is_present(row_start + x, &row[x]);
            let mut spans = Vec::new();
            let mut x = 0;
            while x < row.len() {
                while x < row.len() && !is_present(x) {
                    x += 1;
                }
                let start = x;
                while x < row.len() && is_present(x) {
                    x += 1;
                }
                if start < x {
                    spans.push(PresentSpan {
                        range: row_start + start..row_start + x,
                        aabb: Aabb3u::new(
                            UVec3::new(start as u32, y, z),
                            UVec3::new(x as u32, y + 1, z + 1),
                        ),
                    });
                }
            }
            spans
        })
        .collect()
}

fn write_f32_values(grid: &mut MsgScalarGrid, aabb: Aabb3u, values: &[f32]) -> Result<()> {
    grid.write_f32_values(aabb, values)
        .map_err(|error| anyhow::anyhow!("writing Float32 values to MSG grid: {error:?}"))
}

fn write_f64_values(grid: &mut MsgScalarGrid, aabb: Aabb3u, values: &[f64]) -> Result<()> {
    grid.write_f64_values(aabb, values)
        .map_err(|error| anyhow::anyhow!("writing Float64 values to MSG grid: {error:?}"))
}

fn linear_point(index: usize, extent: UVec3) -> UVec3 {
    let nx = extent.x as usize;
    let ny = extent.y as usize;
    let z = index / (nx * ny);
    let remainder = index % (nx * ny);
    let y = remainder / nx;
    let x = remainder % nx;
    UVec3::new(x as u32, y as u32, z as u32)
}

fn parse_extent(value: &str) -> Result<[i32; 6]> {
    parse_fixed_list(value)
}

fn extent_size(extent: [i32; 6]) -> Result<UVec3> {
    fn axis(min: i32, max: i32) -> Result<u32> {
        ensure!(max >= min, "VTI extent maximum is less than its minimum");
        let size = i64::from(max) - i64::from(min) + 1;
        u32::try_from(size).context("VTI extent is too large")
    }
    Ok(UVec3::new(
        axis(extent[0], extent[1])?,
        axis(extent[2], extent[3])?,
        axis(extent[4], extent[5])?,
    ))
}

fn point_count(extent: UVec3) -> Result<usize> {
    (extent.x as usize)
        .checked_mul(extent.y as usize)
        .and_then(|count| count.checked_mul(extent.z as usize))
        .context("VTI point count overflows usize")
}

fn grid_to_world(origin: [f64; 3], direction: [f64; 9]) -> DMat4 {
    // VTK serializes Direction in row-major order; glam takes column-major columns.
    DMat4::from_cols_array(&[
        direction[0],
        direction[3],
        direction[6],
        0.0,
        direction[1],
        direction[4],
        direction[7],
        0.0,
        direction[2],
        direction[5],
        direction[8],
        0.0,
        origin[0],
        origin[1],
        origin[2],
        1.0,
    ])
}

fn parse_fixed_list<T, const N: usize>(value: &str) -> Result<[T; N]>
where
    T: FromStr,
    T::Err: Send + Sync + Error + 'static,
{
    let values = value
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<Vec<T>, _>>()
        .context("parsing VTI numeric list")?;
    values.try_into().map_err(|values: Vec<T>| {
        anyhow::anyhow!(
            "VTI numeric list has {} entries; expected {N}",
            values.len()
        )
    })
}

fn required_attribute<'a>(node: Node<'a, '_>, name: &str) -> Result<&'a str> {
    node.attribute(name)
        .with_context(|| format!("missing required VTI attribute {name:?}"))
}

fn check_required_attribute(node: Node<'_, '_>, name: &str, expected: &str) -> Result<()> {
    let actual = required_attribute(node, name)?;
    ensure!(
        actual == expected,
        "VTI attribute {name:?} is {actual:?}; expected {expected:?}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary_f32(values: &[f32]) -> String {
        let mut bytes = Vec::with_capacity(8 + values.len() * 4);
        bytes.extend_from_slice(&(values.len() as u64 * 4).to_le_bytes());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        BASE64_STANDARD.encode(bytes)
    }

    fn binary_f64(values: &[f64]) -> String {
        let mut bytes = Vec::with_capacity(8 + values.len() * 8);
        bytes.extend_from_slice(&(values.len() as u64 * 8).to_le_bytes());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        BASE64_STANDARD.encode(bytes)
    }

    fn document(point_arrays: &str, field_data: &str) -> roxmltree::Document<'static> {
        let xml = format!(
            r#"<VTKFile type="ImageData" byte_order="LittleEndian" header_type="UInt64">
              <ImageData WholeExtent="-1 0 2 2 0 0" Origin="10 20 30" Spacing="2 3 4"
                         Direction="0 -1 0 1 0 0 0 0 1">
                {field_data}
                <Piece Extent="-1 0 2 2 0 0"><PointData>{point_arrays}</PointData></Piece>
              </ImageData>
            </VTKFile>"#
        );
        roxmltree::Document::parse(Box::leak(xml.into_boxed_str())).unwrap()
    }

    #[test]
    fn imports_geometry_and_decomposes_vectors() {
        let vector = binary_f32(&[1.0, 2.0, f32::NAN, 4.0]);
        let document = document(
            &format!(
                r#"<DataArray type="Float32" Name="velocity" NumberOfComponents="2" format="binary">{vector}</DataArray>"#
            ),
            "",
        );
        let dataset =
            parse_root(document.root_element(), &VtiImportOptions::default(), None).unwrap();

        assert_eq!(dataset.time(), 0.0);
        assert_eq!(dataset.levels()[0].index_origin, IVec3::new(-1, 2, 0));
        assert_eq!(dataset.levels()[0].point_extent, UVec3::new(2, 1, 1));
        assert_eq!(dataset.levels()[0].scale, DVec3::new(2.0, 3.0, 4.0));
        assert_eq!(
            dataset.geometry().point_to_world(
                dataset.levels()[0].index_origin,
                dataset.levels()[0].scale,
                UVec3::ZERO,
            ),
            DVec3::new(4.0, 18.0, 30.0)
        );
        assert_eq!(
            dataset
                .fields()
                .iter()
                .map(MsgField::name)
                .collect::<Vec<_>>(),
            ["velocity_x", "velocity_y"]
        );
        assert_eq!(
            dataset.field("velocity_x").unwrap().levels()[0]
                .values()
                .get(UVec3::ZERO),
            Some(1.0)
        );
        assert_eq!(
            dataset.field("velocity_x").unwrap().levels()[0]
                .values()
                .get(UVec3::X),
            None
        );
        assert_eq!(
            dataset.field("velocity_y").unwrap().levels()[0]
                .values()
                .get(UVec3::X),
            Some(4.0)
        );
    }

    #[test]
    fn optionally_imports_vector_magnitudes() {
        let velocity = binary_f32(&[3.0, -4.0, 12.0, 0.0, 0.0, 0.0]);
        let large = binary_f64(&[1e308, 1e308, 0.0, 0.0, 1e-308, 0.0, 0.0, 0.0]);
        let document = document(
            &format!(
                r#"<DataArray type="Float32" Name="velocity" NumberOfComponents="3" format="binary">{velocity}</DataArray>
                   <DataArray type="Float64" Name="large" NumberOfComponents="4" format="binary">{large}</DataArray>"#
            ),
            "",
        );
        let options = VtiImportOptions {
            vector_magnitude: true,
            ..Default::default()
        };
        let dataset = parse_root(document.root_element(), &options, None).unwrap();
        assert_eq!(dataset.fields().len(), 9);
        let velocity = dataset.field("velocity_magnitude").unwrap();
        assert_eq!(velocity.scalar_type(), MsgScalarType::F64);
        let values = velocity.levels()[0].values();
        assert_eq!(values.get(UVec3::ZERO), Some(13.0));
        assert_eq!(values.get(UVec3::X), Some(0.0));
        let large = dataset.field("large_magnitude").unwrap();
        let values = large.levels()[0].values();
        let magnitude = values.get(UVec3::ZERO).unwrap();
        assert!((magnitude / 1e308 - 2.0_f64.sqrt()).abs() < 1e-15);
        assert_eq!(values.get(UVec3::X), Some(1e-308));
    }

    #[test]
    fn imports_signed_byte_validity_mask_as_labels() {
        let mask = BASE64_STANDARD.encode([2, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let scalar = binary_f64(&[10.0, 0.0]);
        let vector = binary_f32(&[20.0, 30.0, 40.0, f32::NAN]);
        let document = document(
            &format!(
                r#"<DataArray type="Float64" Name="scalar" format="binary">{scalar}</DataArray>
                   <DataArray type="Float32" Name="vector" NumberOfComponents="2" format="binary">{vector}</DataArray>
                   <DataArray type="Int8" Name="vtkValidPointMask" format="binary">{mask}</DataArray>"#
            ),
            "",
        );
        let dataset =
            parse_root(document.root_element(), &VtiImportOptions::default(), None).unwrap();
        let field = dataset.field("vtkValidPointMask").unwrap();
        assert_eq!(field.scalar_type(), MsgScalarType::LabelU8);
        let values = field.levels()[0].values();
        assert_eq!(values.get(UVec3::ZERO), Some(0.0));
        assert_eq!(values.get(UVec3::X), Some(1.0));

        let selected = VtiImportOptions {
            fields: vec!["scalar".into(), "vector".into()],
            vector_magnitude: true,
        };
        let filtered = parse_root(document.root_element(), &selected, None).unwrap();
        assert!(filtered.field(VALID_POINT_MASK).is_none());
        assert!(filtered.field("scalar_magnitude").is_none());
        let magnitude = filtered.field("vector_magnitude").unwrap();
        assert_eq!(magnitude.levels()[0].values().present_point_count(), 0);
        for dataset in [dataset, filtered] {
            for (name, valid_value) in [
                ("scalar", Some(0.0)),
                ("vector_x", Some(40.0)),
                ("vector_y", None),
            ] {
                let values = dataset.field(name).unwrap().levels()[0].values();
                assert_eq!(values.get(UVec3::ZERO), None);
                assert_eq!(values.get(UVec3::X), valid_value);
            }
        }
    }

    #[test]
    fn reads_time_and_filters_arrays() {
        let keep = binary_f64(&[5.0, 6.0]);
        let skip = binary_f32(&[7.0, 8.0]);
        let time = binary_f64(&[2.05]);
        let arrays = format!(
            r#"<DataArray type="Float64" Name="keep" format="binary">{keep}</DataArray>
               <DataArray type="Float32" Name="skip" format="binary">{skip}</DataArray>"#
        );
        let field_data = format!(
            r#"<FieldData><DataArray type="Float64" Name="TimeValue" format="binary">{time}</DataArray></FieldData>"#
        );
        let document = document(&arrays, &field_data);
        let dataset = parse_root(
            document.root_element(),
            &VtiImportOptions {
                fields: vec!["keep".into()],
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(dataset.time(), 2.05);
        assert_eq!(
            dataset
                .fields()
                .iter()
                .map(MsgField::name)
                .collect::<Vec<_>>(),
            ["keep"]
        );
    }

    #[test]
    fn bulk_writes_then_clears_rare_non_finite_values() {
        let extent = UVec3::new(64, 1, 1);
        let mut values = (0..64).map(|value| value as f32).collect::<Vec<_>>();
        values[37] = f32::INFINITY;

        let level = field_level(
            &values,
            extent,
            None,
            MsgScalarType::F32,
            |value| value.is_finite(),
            write_f32_values,
        )
        .unwrap();
        assert_eq!(level.values().present_point_count(), 63);
        assert_eq!(level.values().get(UVec3::new(36, 0, 0)), Some(36.0));
        assert_eq!(level.values().get(UVec3::new(37, 0, 0)), None);
        assert_eq!(level.values().get(UVec3::new(38, 0, 0)), Some(38.0));
    }

    #[test]
    fn imports_raw_appended_arrays_by_offset() {
        let metadata =
            br#"<VTKFile type="ImageData" byte_order="LittleEndian" header_type="UInt64">
          <ImageData WholeExtent="0 1 0 0 0 0" Origin="1 2 3" Spacing="1 1 1">
            <FieldData>
              <DataArray type="Float64" Name="TimeValue" format="appended" offset="0"/>
            </FieldData>
            <Piece Extent="0 1 0 0 0 0">
              <PointData>
                <DataArray type="Float32" Name="velocity" NumberOfComponents="2"
                           format="appended" offset="16"/>
              </PointData>
            </Piece>
          </ImageData>
          <AppendedData encoding="raw">_"#;
        let mut source = metadata.to_vec();
        source.extend_from_slice(&8_u64.to_le_bytes());
        source.extend_from_slice(&2.5_f64.to_le_bytes());
        source.extend_from_slice(&16_u64.to_le_bytes());
        for value in [1.0_f32, 2.0, f32::from_bits(0x7fff_ffff), 4.0] {
            source.extend_from_slice(&value.to_le_bytes());
        }
        source.extend_from_slice(b"</AppendedData></VTKFile>");

        let dataset = parse_vti_bytes(&source, &VtiImportOptions::default()).unwrap();
        assert_eq!(dataset.time(), 2.5);
        assert_eq!(
            dataset
                .fields()
                .iter()
                .map(MsgField::name)
                .collect::<Vec<_>>(),
            ["velocity_x", "velocity_y"]
        );
        assert_eq!(
            dataset.field("velocity_x").unwrap().levels()[0]
                .values()
                .get(UVec3::ZERO),
            Some(1.0)
        );
        assert_eq!(
            dataset.field("velocity_x").unwrap().levels()[0]
                .values()
                .get(UVec3::X),
            None
        );
        assert_eq!(
            dataset.field("velocity_y").unwrap().levels()[0]
                .values()
                .get(UVec3::X),
            Some(4.0)
        );
    }

    #[test]
    fn rejects_mismatched_payload_length() {
        let values = binary_f32(&[1.0]);
        let document = document(
            &format!(
                r#"<DataArray type="Float32" Name="short" format="binary">{values}</DataArray>"#
            ),
            "",
        );
        let error =
            parse_root(document.root_element(), &VtiImportOptions::default(), None).unwrap_err();
        assert!(error.to_string().contains("PointData array"));
        assert!(format!("{error:#}").contains("expected 8"));
    }

    #[test]
    fn rejects_non_image_vtk_root() {
        let document = roxmltree::Document::parse(
            r#"<VTKFile type="PolyData" byte_order="LittleEndian"><PolyData/></VTKFile>"#,
        )
        .unwrap();
        let error =
            parse_root(document.root_element(), &VtiImportOptions::default(), None).unwrap_err();
        assert!(error.to_string().contains("type"));
    }

    #[test]
    #[ignore = "set MSG_VTI_TEST_FILE to run against a large external fixture"]
    fn imports_external_vti_fixture() {
        let path = std::env::var("MSG_VTI_TEST_FILE").expect("MSG_VTI_TEST_FILE is not set");
        let fields = std::env::var("MSG_VTI_TEST_FIELDS")
            .ok()
            .map(|names| names.split(',').map(str::to_owned).collect())
            .unwrap_or_default();
        let (dataset, _) = import_vti(
            path,
            &VtiImportOptions {
                fields,
                ..Default::default()
            },
        )
        .unwrap();
        dataset.validate().unwrap();
        assert!(!dataset.fields().is_empty());
    }
}
