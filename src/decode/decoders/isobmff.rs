//! Minimal, bounds-checked pure-Rust ISOBMFF / MIAF container parser for AVIF
//! (and `ftyp` brand sniffing to cleanly separate AVIF from HEIC).

use std::collections::HashMap;
use std::io;

use super::pipeline::Orientation;
use crate::decode::{DecodeError, DecodeLimits};

const MAX_ITEMS: usize = 65_536;
const MAX_PROPERTIES: usize = 65_536;
const MAX_EXTENTS_PER_ITEM: usize = 4_096;
const MAX_GRID_TILES: usize = 16_384;

pub(super) const ALPHA_AUX_URN: &str = "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum IsobmffKind {
    Avif,
    Heic,
}

/// Sniffs an ISOBMFF `ftyp` box to classify AVIF vs. HEIC/HEIF without ever
/// letting HEIC hijack AVIF files.
pub(super) fn sniff_isobmff_brand(bytes: &[u8]) -> Option<IsobmffKind> {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    let size32 = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let (header_len, declared_size) = if size32 == 1 {
        if bytes.len() < 24 {
            return None;
        }
        let large = u64::from_be_bytes(bytes[8..16].try_into().ok()?);
        if large < 24 {
            return None;
        }
        (16_usize, usize::try_from(large).unwrap_or(usize::MAX))
    } else if size32 == 0 {
        (8_usize, bytes.len())
    } else {
        let size = size32 as usize;
        if size < 16 {
            return None;
        }
        (8_usize, size)
    };
    let inspect_end = declared_size.min(bytes.len());
    let major = bytes.get(header_len..header_len + 4)?;

    let mut is_avif = is_avif_brand(major);
    let mut is_heic = is_heic_brand(major);
    let mut is_mif = matches!(major, b"mif1" | b"msf1" | b"miaf");

    let mut pos = header_len + 8;
    while pos + 4 <= inspect_end {
        let brand = &bytes[pos..pos + 4];
        if is_avif_brand(brand) {
            is_avif = true;
        } else if is_heic_brand(brand) {
            is_heic = true;
        } else if matches!(brand, b"mif1" | b"msf1") {
            is_mif = true;
        }
        pos += 4;
    }

    // AVIF always takes precedence so generic `mif1`/`miaf` brands never route
    // an AVIF file to HEIC.
    if is_avif {
        Some(IsobmffKind::Avif)
    } else if is_heic || is_mif {
        Some(IsobmffKind::Heic)
    } else {
        None
    }
}

fn is_avif_brand(brand: &[u8]) -> bool {
    matches!(brand, b"avif" | b"avis" | b"MA1B" | b"MA1A")
}

fn is_heic_brand(brand: &[u8]) -> bool {
    matches!(
        brand,
        b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"hevm" | b"hevs"
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct NclxColor {
    pub(super) primaries: u16,
    pub(super) transfer: u16,
    pub(super) matrix: u16,
    pub(super) full_range: bool,
}

#[derive(Clone, Debug)]
pub(super) enum ColorBox {
    Nclx(NclxColor),
    Icc(Vec<u8>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ContentLightLevel {
    pub(super) max_cll: u16,
    pub(super) max_fall: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MasteringDisplay {
    /// Peak luminance in `1/10_000` cd/m² (nits = `max_luminance / 10_000.0`).
    pub(super) max_luminance: u32,
}

#[derive(Clone, Debug)]
pub(super) enum ItemProperty {
    ImageExtents { width: u32, height: u32 },
    Color(ColorBox),
    ContentLightLevel(ContentLightLevel),
    MasteringDisplay(MasteringDisplay),
    Rotation(u8),
    Mirror(u8),
    AuxiliaryType(String),
    Unknown,
}

#[derive(Clone, Debug)]
pub(super) struct ItemInfo {
    pub(super) item_type: [u8; 4],
    pub(super) content_type: Option<String>,
}

#[derive(Clone, Copy, Debug)]
struct ItemExtent {
    offset: u64,
    length: u64,
}

#[derive(Clone, Debug)]
struct ItemLocation {
    construction_method: u8,
    base_offset: u64,
    extents: Vec<ItemExtent>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GridDescriptor {
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) output_width: u32,
    pub(super) output_height: u32,
}

/// Parsed MIAF/AVIF `meta` container.
pub(super) struct AvifContainer<'a> {
    file: &'a [u8],
    pub(super) primary_item_id: u32,
    items: HashMap<u32, ItemInfo>,
    locations: HashMap<u32, ItemLocation>,
    idat: Option<&'a [u8]>,
    properties: Vec<ItemProperty>,
    /// Ordered 1-based property indices associated with each item (`ipma`).
    property_map: HashMap<u32, Vec<usize>>,
    /// `iref` references: `(ref_type, from_item_id)` -> ordered `to_item_ids`.
    references: HashMap<([u8; 4], u32), Vec<u32>>,
    /// `altr` entity groups from `grpl`.
    pub(super) alt_groups: Vec<Vec<u32>>,
}

impl<'a> AvifContainer<'a> {
    pub(super) fn parse(bytes: &'a [u8], limits: DecodeLimits) -> Result<Self, DecodeError> {
        let mut meta_payload: Option<&'a [u8]> = None;
        for box_slice in BoxIter::new(bytes) {
            let box_slice = box_slice?;
            if box_slice.box_type == *b"meta" {
                meta_payload = Some(box_slice.payload);
                break;
            }
        }
        let meta_payload = meta_payload.ok_or_else(|| format_err("AVIF missing meta box"))?;
        if meta_payload.len() < 4 {
            return Err(format_err("AVIF meta box truncated"));
        }
        // `meta` is a FullBox (4 bytes of version + flags).
        let meta_children = &meta_payload[4..];

        let mut primary_item_id: Option<u32> = None;
        let mut items = HashMap::new();
        let mut locations = HashMap::new();
        let mut idat: Option<&'a [u8]> = None;
        let mut properties = Vec::new();
        let mut property_map = HashMap::new();
        let mut references = HashMap::new();
        let mut alt_groups = Vec::new();

        let mut budget = MetaBudget::new(limits.memory_ceiling_bytes);
        for child in BoxIter::new(meta_children) {
            let child = child?;
            match &child.box_type {
                b"pitm" => primary_item_id = Some(parse_pitm(child.payload)?),
                b"iinf" => parse_iinf(child.payload, &mut items)?,
                b"iloc" => parse_iloc(child.payload, &mut locations, &mut budget)?,
                b"idat" => idat = Some(child.payload),
                b"iprp" => parse_iprp(child.payload, &mut properties, &mut property_map, &mut budget)?,
                b"iref" => parse_iref(child.payload, &mut references, &mut budget)?,
                b"grpl" => parse_grpl(child.payload, &mut alt_groups, &mut budget)?,
                _ => {}
            }
        }

        let primary_item_id =
            primary_item_id.ok_or_else(|| format_err("AVIF meta box missing pitm"))?;
        let container = Self {
            file: bytes,
            primary_item_id,
            items,
            locations,
            idat,
            properties,
            property_map,
            references,
            alt_groups,
        };
        Ok(container)
    }

    pub(super) fn item_info(&self, item_id: u32) -> Option<&ItemInfo> {
        self.items.get(&item_id)
    }

    pub(super) fn item_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.items.keys().copied()
    }

    /// Returns the ordered properties associated with `item_id` per `ipma`.
    pub(super) fn item_properties(&self, item_id: u32) -> Vec<&ItemProperty> {
        let Some(indices) = self.property_map.get(&item_id) else {
            return Vec::new();
        };
        indices
            .iter()
            .filter_map(|&index| index.checked_sub(1).and_then(|i| self.properties.get(i)))
            .collect()
    }

    /// Resolves `ispe` width & height for `item_id`.
    pub(super) fn item_extents(&self, item_id: u32) -> Option<(u32, u32)> {
        self.item_properties(item_id).into_iter().find_map(|prop| {
            if let ItemProperty::ImageExtents { width, height } = *prop {
                Some((width, height))
            } else {
                None
            }
        })
    }

    /// Composes all `irot` and `imir` properties associated with `item_id` in
    /// exact `ipma` property order per MIAF/AVIF.
    pub(super) fn item_orientation(&self, item_id: u32) -> Orientation {
        let mut orientation = Orientation::Identity;
        for prop in self.item_properties(item_id) {
            match *prop {
                ItemProperty::Rotation(angle) => {
                    orientation = orientation.compose_irot(angle);
                }
                ItemProperty::Mirror(axis) => {
                    orientation = orientation.compose_imir(axis);
                }
                _ => {}
            }
        }
        orientation
    }

    pub(super) fn item_color_boxes(&self, item_id: u32) -> (Option<NclxColor>, Option<&[u8]>) {
        let mut nclx = None;
        let mut icc = None;
        for prop in self.item_properties(item_id) {
            if let ItemProperty::Color(color) = prop {
                match color {
                    ColorBox::Nclx(v) => {
                        nclx.get_or_insert(*v);
                    }
                    ColorBox::Icc(bytes) => {
                        icc.get_or_insert(bytes.as_slice());
                    }
                }
            }
        }
        (nclx, icc)
    }

    pub(super) fn item_clli(&self, item_id: u32) -> Option<ContentLightLevel> {
        self.item_properties(item_id).into_iter().find_map(|prop| {
            if let ItemProperty::ContentLightLevel(clli) = *prop {
                Some(clli)
            } else {
                None
            }
        })
    }

    pub(super) fn item_mdcv(&self, item_id: u32) -> Option<MasteringDisplay> {
        self.item_properties(item_id).into_iter().find_map(|prop| {
            if let ItemProperty::MasteringDisplay(mdcv) = *prop {
                Some(mdcv)
            } else {
                None
            }
        })
    }

    pub(super) fn item_aux_urn(&self, item_id: u32) -> Option<&str> {
        self.item_properties(item_id).into_iter().find_map(|prop| {
            if let ItemProperty::AuxiliaryType(urn) = prop {
                Some(urn.as_str())
            } else {
                None
            }
        })
    }

    pub(super) fn references_from(&self, ref_type: [u8; 4], from_id: u32) -> &[u32] {
        self.references
            .get(&(ref_type, from_id))
            .map_or(&[], Vec::as_slice)
    }

    /// Finds all item IDs that reference `target_id` with `ref_type`.
    pub(super) fn items_referencing(&self, ref_type: [u8; 4], target_id: u32) -> Vec<u32> {
        let mut found = Vec::new();
        for (&(kind, from_id), targets) in &self.references {
            if kind == ref_type && targets.contains(&target_id) {
                found.push(from_id);
            }
        }
        found.sort_unstable();
        found
    }

    /// Finds the auxiliary alpha item attached to `target_id`, plus whether the
    /// color item marks alpha as premultiplied via a `prem` reference.
    pub(super) fn find_alpha_item(&self, target_id: u32) -> Option<(u32, bool)> {
        let alpha_id = self
            .items_referencing(*b"auxl", target_id)
            .into_iter()
            .find(|&aux_id| self.item_aux_urn(aux_id) == Some(ALPHA_AUX_URN))?;
        let premultiplied = self.references_from(*b"prem", target_id).contains(&alpha_id);
        Some((alpha_id, premultiplied))
    }

    /// Finds EXIF and XMP metadata items referencing `target_id` via `cdsc`.
    pub(super) fn find_metadata_items(&self, target_id: u32) -> (Option<u32>, Option<u32>) {
        let mut exif_id = None;
        let mut xmp_id = None;
        for id in self.items_referencing(*b"cdsc", target_id) {
            let Some(info) = self.item_info(id) else {
                continue;
            };
            if info.item_type == *b"Exif" {
                exif_id.get_or_insert(id);
            } else if info.item_type == *b"mime"
                && info
                    .content_type
                    .as_deref()
                    .is_some_and(|ct| ct.eq_ignore_ascii_case("application/rdf+xml"))
            {
                xmp_id.get_or_insert(id);
            }
        }
        (exif_id, xmp_id)
    }

    /// Reads the assembled payload bytes for `item_id`, enforcing `max_bytes`.
    pub(super) fn read_item_bytes(
        &self,
        item_id: u32,
        max_bytes: usize,
    ) -> Result<Vec<u8>, DecodeError> {
        let loc = self
            .locations
            .get(&item_id)
            .ok_or_else(|| format_err(format!("AVIF item {item_id} has no iloc entry")))?;
        let source = match loc.construction_method {
            0 => self.file,
            1 => self
                .idat
                .ok_or_else(|| format_err("AVIF iloc references missing idat box"))?,
            other => {
                return Err(format_err(format!(
                    "unsupported AVIF iloc construction method {other}"
                )));
            }
        };

        let mut total_len = 0_usize;
        for extent in &loc.extents {
            let len = usize::try_from(extent.length).map_err(|_| DecodeError::SizeOverflow)?;
            total_len = total_len
                .checked_add(len)
                .ok_or(DecodeError::SizeOverflow)?;
            if total_len > max_bytes {
                return Err(DecodeError::DecoderMemoryLimit { limit: max_bytes });
            }
        }

        let mut out = Vec::new();
        out.try_reserve(total_len)
            .map_err(|source| DecodeError::ScratchAllocation {
                required: total_len,
                source,
            })?;
        for extent in &loc.extents {
            let start_u64 = loc
                .base_offset
                .checked_add(extent.offset)
                .ok_or(DecodeError::SizeOverflow)?;
            let end_u64 = start_u64
                .checked_add(extent.length)
                .ok_or(DecodeError::SizeOverflow)?;
            let start = usize::try_from(start_u64).map_err(|_| DecodeError::SizeOverflow)?;
            let end = usize::try_from(end_u64).map_err(|_| DecodeError::SizeOverflow)?;
            let slice = source
                .get(start..end)
                .ok_or_else(|| format_err("AVIF iloc extent out of bounds"))?;
            out.extend_from_slice(slice);
        }
        Ok(out)
    }

    /// Parses a `grid` derived-item descriptor and validates tile count bounds.
    pub(super) fn parse_grid(&self, item_id: u32) -> Result<(GridDescriptor, &[u32]), DecodeError> {
        let bytes = self.read_item_bytes(item_id, 64)?;
        let mut cursor = Cursor::new(&bytes);
        let version = cursor.u8()?;
        if version != 0 {
            return Err(format_err(format!("unsupported AVIF grid version {version}")));
        }
        let flags = cursor.u8()?;
        let rows = u32::from(cursor.u8()?) + 1;
        let columns = u32::from(cursor.u8()?) + 1;
        let tile_count = usize::try_from(rows)
            .ok()
            .and_then(|r| usize::try_from(columns).ok().and_then(|c| r.checked_mul(c)))
            .ok_or(DecodeError::SizeOverflow)?;
        if tile_count == 0 || tile_count > MAX_GRID_TILES {
            return Err(format_err("AVIF grid tile count exceeds limit"));
        }
        let (output_width, output_height) = if flags & 1 == 0 {
            (u32::from(cursor.u16()?), u32::from(cursor.u16()?))
        } else {
            (cursor.u32()?, cursor.u32()?)
        };
        if output_width == 0 || output_height == 0 {
            return Err(DecodeError::InvalidDimensions {
                width: output_width,
                height: output_height,
            });
        }
        let tile_ids = self.references_from(*b"dimg", item_id);
        if tile_ids.len() != tile_count {
            return Err(format_err(format!(
                "AVIF grid references {} tiles, expected {tile_count}",
                tile_ids.len()
            )));
        }
        Ok((
            GridDescriptor {
                rows,
                columns,
                output_width,
                output_height,
            },
            tile_ids,
        ))
    }
}

/// Strips the 4-byte ISO/IEC 23008-12 `exif_tiff_header_offset` prefix from an
/// ISOBMFF `Exif` item payload and returns the raw TIFF bytes.
pub(super) fn strip_isobmff_exif_header(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < 4 {
        return None;
    }
    let offset = usize::try_from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])).ok()?;
    let tiff_start = 4_usize.checked_add(offset)?;
    let slice = bytes.get(tiff_start..)?;
    (!slice.is_empty()).then_some(slice)
}

// ---------------------------------------------------------------------------
// Box & sub-box parsers
// ---------------------------------------------------------------------------

struct BoxSlice<'a> {
    box_type: [u8; 4],
    payload: &'a [u8],
}

struct BoxIter<'a> {
    remaining: &'a [u8],
}

impl<'a> BoxIter<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { remaining: bytes }
    }
}

impl<'a> Iterator for BoxIter<'a> {
    type Item = Result<BoxSlice<'a>, DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining.is_empty() {
            return None;
        }
        if self.remaining.len() < 8 {
            self.remaining = &[];
            return Some(Err(format_err("truncated ISOBMFF box header")));
        }
        let size32 = u32::from_be_bytes([
            self.remaining[0],
            self.remaining[1],
            self.remaining[2],
            self.remaining[3],
        ]);
        let box_type = [
            self.remaining[4],
            self.remaining[5],
            self.remaining[6],
            self.remaining[7],
        ];
        let (header_len, total_len) = match size32 {
            0 => (8_usize, self.remaining.len()),
            1 => {
                if self.remaining.len() < 16 {
                    self.remaining = &[];
                    return Some(Err(format_err("truncated 64-bit ISOBMFF box header")));
                }
                let size64 = u64::from_be_bytes(
                    self.remaining[8..16]
                        .try_into()
                        .expect("eight-byte large size"),
                );
                let Ok(len) = usize::try_from(size64) else {
                    self.remaining = &[];
                    return Some(Err(DecodeError::SizeOverflow));
                };
                (16_usize, len)
            }
            n => (8_usize, n as usize),
        };
        if total_len < header_len || total_len > self.remaining.len() {
            self.remaining = &[];
            return Some(Err(format_err("ISOBMFF box extends past parent boundary")));
        }
        let payload = &self.remaining[header_len..total_len];
        self.remaining = &self.remaining[total_len..];
        Some(Ok(BoxSlice { box_type, payload }))
    }
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| format_err("unexpected end of ISOBMFF box"))?;
        self.0 = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, DecodeError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, DecodeError> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, DecodeError> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn uint_n(&mut self, size: u8) -> Result<u64, DecodeError> {
        match size {
            0 => Ok(0),
            4 => Ok(u64::from(self.u32()?)),
            8 => {
                let b = self.take(8)?;
                Ok(u64::from_be_bytes(b.try_into().expect("eight bytes")))
            }
            other => Err(format_err(format!("invalid iloc integer width {other}"))),
        }
    }

    fn full_box_header(&mut self) -> Result<(u8, u32), DecodeError> {
        let b = self.take(4)?;
        let version = b[0];
        let flags = u32::from_be_bytes([0, b[1], b[2], b[3]]);
        Ok((version, flags))
    }

    fn cstring(&mut self) -> String {
        let end = self
            .0
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.0.len());
        let text = String::from_utf8_lossy(&self.0[..end]).into_owned();
        self.0 = if end < self.0.len() {
            &self.0[end + 1..]
        } else {
            &[]
        };
        text
    }
}

fn parse_pitm(payload: &[u8]) -> Result<u32, DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, _) = c.full_box_header()?;
    if version == 0 {
        Ok(u32::from(c.u16()?))
    } else {
        c.u32()
    }
}

fn parse_iinf(payload: &[u8], items: &mut HashMap<u32, ItemInfo>) -> Result<(), DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, _) = c.full_box_header()?;
    let count = if version == 0 {
        usize::from(c.u16()?)
    } else {
        usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?
    };
    if count > MAX_ITEMS {
        return Err(format_err("AVIF item count exceeds limit"));
    }
    for child in BoxIter::new(c.0) {
        let child = child?;
        if child.box_type != *b"infe" {
            continue;
        }
        if items.len() >= MAX_ITEMS {
            return Err(format_err("AVIF item count exceeds limit"));
        }
        let mut ic = Cursor::new(child.payload);
        let (infe_ver, _) = ic.full_box_header()?;
        if infe_ver < 2 {
            continue;
        }
        let item_id = if infe_ver == 2 {
            u32::from(ic.u16()?)
        } else {
            ic.u32()?
        };
        let _protection_index = ic.u16()?;
        let type_bytes = ic.take(4)?;
        let item_type = [type_bytes[0], type_bytes[1], type_bytes[2], type_bytes[3]];
        let _item_name = ic.cstring();
        let content_type = if item_type == *b"mime" && !ic.0.is_empty() {
            Some(ic.cstring())
        } else {
            None
        };
        items.insert(
            item_id,
            ItemInfo {
                item_type,
                content_type,
            },
        );
    }
    Ok(())
}

struct MetaBudget {
    limit: usize,
    used: usize,
}

impl MetaBudget {
    const fn new(limit: usize) -> Self {
        Self { limit, used: 0 }
    }

    fn charge(&mut self, bytes: usize) -> Result<(), DecodeError> {
        let next = self
            .used
            .checked_add(bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        if next > self.limit {
            return Err(DecodeError::DecoderMemoryLimit { limit: self.limit });
        }
        self.used = next;
        Ok(())
    }
}

fn parse_iloc(
    payload: &[u8],
    locations: &mut HashMap<u32, ItemLocation>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, _) = c.full_box_header()?;
    if version > 2 {
        return Err(format_err(format!("unsupported iloc version {version}")));
    }
    let sizes1 = c.u8()?;
    let sizes2 = c.u8()?;
    let offset_size = sizes1 >> 4;
    let length_size = sizes1 & 0x0F;
    let base_offset_size = sizes2 >> 4;
    let index_size = if version == 1 || version == 2 {
        sizes2 & 0x0F
    } else {
        0
    };
    let extent_bytes = usize::from(index_size) + usize::from(offset_size) + usize::from(length_size);
    let item_count = if version < 2 {
        usize::from(c.u16()?)
    } else {
        usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?
    };
    if item_count > MAX_ITEMS || locations.len().saturating_add(item_count) > MAX_ITEMS {
        return Err(format_err("AVIF iloc item count exceeds limit"));
    }
    for _ in 0..item_count {
        let item_id = if version < 2 {
            u32::from(c.u16()?)
        } else {
            c.u32()?
        };
        let construction_method = if version == 1 || version == 2 {
            (c.u16()? & 0x000F) as u8
        } else {
            0
        };
        let _data_ref_index = c.u16()?;
        let base_offset = c.uint_n(base_offset_size)?;
        let extent_count = usize::from(c.u16()?);
        if extent_count > MAX_EXTENTS_PER_ITEM {
            return Err(format_err("AVIF iloc extent count exceeds limit"));
        }
        // Reject zero-byte-extent bombs (e.g. offset_size == length_size == 0
        // with large extent_count consuming 0 input bytes per extent).
        if extent_count > 1 && extent_bytes == 0 {
            return Err(format_err("AVIF iloc multiple zero-byte extents"));
        }
        if extent_count
            .checked_mul(extent_bytes)
            .is_none_or(|needed| needed > c.0.len())
        {
            return Err(format_err("AVIF iloc extents truncated"));
        }
        let alloc_bytes = extent_count
            .checked_mul(size_of::<ItemExtent>())
            .ok_or(DecodeError::SizeOverflow)?;
        budget.charge(alloc_bytes)?;
        let mut extents = Vec::new();
        extents
            .try_reserve_exact(extent_count)
            .map_err(|source| DecodeError::ScratchAllocation {
                required: alloc_bytes,
                source,
            })?;
        for _ in 0..extent_count {
            if (version == 1 || version == 2) && index_size > 0 {
                let _extent_index = c.uint_n(index_size)?;
            }
            let offset = c.uint_n(offset_size)?;
            let length = c.uint_n(length_size)?;
            extents.push(ItemExtent { offset, length });
        }
        locations.insert(
            item_id,
            ItemLocation {
                construction_method,
                base_offset,
                extents,
            },
        );
    }
    Ok(())
}

fn parse_iprp(
    payload: &[u8],
    properties: &mut Vec<ItemProperty>,
    property_map: &mut HashMap<u32, Vec<usize>>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    for child in BoxIter::new(payload) {
        let child = child?;
        match &child.box_type {
            b"ipco" => parse_ipco(child.payload, properties)?,
            b"ipma" => parse_ipma(child.payload, property_map, budget)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_ipco(payload: &[u8], properties: &mut Vec<ItemProperty>) -> Result<(), DecodeError> {
    for child in BoxIter::new(payload) {
        let child = child?;
        if properties.len() >= MAX_PROPERTIES {
            return Err(format_err("AVIF ipco property count exceeds limit"));
        }
        let prop = match &child.box_type {
            b"ispe" => {
                let mut c = Cursor::new(child.payload);
                let _ = c.full_box_header()?;
                ItemProperty::ImageExtents {
                    width: c.u32()?,
                    height: c.u32()?,
                }
            }
            b"colr" => parse_colr(child.payload)?,
            b"clli" => {
                let mut c = Cursor::new(child.payload);
                ItemProperty::ContentLightLevel(ContentLightLevel {
                    max_cll: c.u16()?,
                    max_fall: c.u16()?,
                })
            }
            b"mdcv" => {
                let mut c = Cursor::new(child.payload);
                // 6x u16 primaries + 2x u16 white point = 16 bytes before max_luminance.
                let _ = c.take(16)?;
                let max_luminance = c.u32()?;
                let _min_luminance = c.u32()?;
                ItemProperty::MasteringDisplay(MasteringDisplay { max_luminance })
            }
            b"irot" => {
                let mut c = Cursor::new(child.payload);
                ItemProperty::Rotation(c.u8()? & 0x03)
            }
            b"imir" => {
                let mut c = Cursor::new(child.payload);
                ItemProperty::Mirror(c.u8()? & 0x01)
            }
            b"auxC" => {
                let mut c = Cursor::new(child.payload);
                let _ = c.full_box_header()?;
                ItemProperty::AuxiliaryType(c.cstring())
            }
            _ => ItemProperty::Unknown,
        };
        properties.push(prop);
    }
    Ok(())
}

fn parse_colr(payload: &[u8]) -> Result<ItemProperty, DecodeError> {
    let mut c = Cursor::new(payload);
    let kind = c.take(4)?;
    match kind {
        b"nclx" => {
            let primaries = c.u16()?;
            let transfer = c.u16()?;
            let matrix = c.u16()?;
            let full_range = (c.u8()? & 0x80) != 0;
            Ok(ItemProperty::Color(ColorBox::Nclx(NclxColor {
                primaries,
                transfer,
                matrix,
                full_range,
            })))
        }
        b"rICC" | b"prof" => Ok(ItemProperty::Color(ColorBox::Icc(c.0.to_vec()))),
        _ => Ok(ItemProperty::Unknown),
    }
}

fn parse_ipma(
    payload: &[u8],
    property_map: &mut HashMap<u32, Vec<usize>>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, flags) = c.full_box_header()?;
    let large_index = (flags & 1) != 0;
    let entry_bytes = if large_index { 2_usize } else { 1_usize };
    let entry_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if entry_count > MAX_ITEMS {
        return Err(format_err("AVIF ipma entry count exceeds limit"));
    }
    for _ in 0..entry_count {
        let item_id = if version < 1 {
            u32::from(c.u16()?)
        } else {
            c.u32()?
        };
        let assoc_count = usize::from(c.u8()?);
        if assoc_count
            .checked_mul(entry_bytes)
            .is_none_or(|needed| needed > c.0.len())
        {
            return Err(format_err("AVIF ipma associations truncated"));
        }
        let alloc_bytes = assoc_count
            .checked_mul(size_of::<usize>())
            .ok_or(DecodeError::SizeOverflow)?;
        budget.charge(alloc_bytes)?;
        let list = property_map.entry(item_id).or_default();
        list.try_reserve(assoc_count)
            .map_err(|source| DecodeError::ScratchAllocation {
                required: alloc_bytes,
                source,
            })?;
        for _ in 0..assoc_count {
            let index = if large_index {
                usize::from(c.u16()? & 0x7FFF)
            } else {
                usize::from(c.u8()? & 0x7F)
            };
            list.push(index);
        }
    }
    Ok(())
}

fn parse_iref(
    payload: &[u8],
    references: &mut HashMap<([u8; 4], u32), Vec<u32>>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, _) = c.full_box_header()?;
    let ref_bytes = if version == 0 { 2_usize } else { 4_usize };
    for child in BoxIter::new(c.0) {
        let child = child?;
        let mut rc = Cursor::new(child.payload);
        let from_id = if version == 0 {
            u32::from(rc.u16()?)
        } else {
            rc.u32()?
        };
        let ref_count = usize::from(rc.u16()?);
        if ref_count > MAX_GRID_TILES {
            return Err(format_err("AVIF iref count exceeds limit"));
        }
        if ref_count
            .checked_mul(ref_bytes)
            .is_none_or(|needed| needed > rc.0.len())
        {
            return Err(format_err("AVIF iref targets truncated"));
        }
        let alloc_bytes = ref_count
            .checked_mul(size_of::<u32>())
            .ok_or(DecodeError::SizeOverflow)?;
        budget.charge(alloc_bytes)?;
        let entry = references.entry((child.box_type, from_id)).or_default();
        entry
            .try_reserve(ref_count)
            .map_err(|source| DecodeError::ScratchAllocation {
                required: alloc_bytes,
                source,
            })?;
        for _ in 0..ref_count {
            let to_id = if version == 0 {
                u32::from(rc.u16()?)
            } else {
                rc.u32()?
            };
            entry.push(to_id);
        }
    }
    Ok(())
}

fn parse_grpl(
    payload: &[u8],
    alt_groups: &mut Vec<Vec<u32>>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    for child in BoxIter::new(payload) {
        let child = child?;
        if child.box_type != *b"altr" {
            continue;
        }
        let mut c = Cursor::new(child.payload);
        let _ = c.full_box_header()?;
        let _group_id = c.u32()?;
        let count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
        if count > MAX_ITEMS {
            return Err(format_err("AVIF altr group size exceeds limit"));
        }
        if count
            .checked_mul(4)
            .is_none_or(|needed| needed > c.0.len())
        {
            return Err(format_err("AVIF altr group truncated"));
        }
        let alloc_bytes = count
            .checked_mul(size_of::<u32>())
            .ok_or(DecodeError::SizeOverflow)?;
        budget.charge(alloc_bytes)?;
        let mut entities = Vec::new();
        entities
            .try_reserve_exact(count)
            .map_err(|source| DecodeError::ScratchAllocation {
                required: alloc_bytes,
                source,
            })?;
        for _ in 0..count {
            entities.push(c.u32()?);
        }
        alt_groups.push(entities);
    }
    Ok(())
}

fn format_err(message: impl Into<String>) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.into(),
    )))
}
