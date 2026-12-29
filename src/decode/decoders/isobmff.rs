//! Minimal, bounds-checked pure-Rust ISOBMFF / MIAF container parser for AVIF
//! (and `ftyp` brand sniffing to cleanly separate AVIF from HEIC).

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use super::pipeline::Orientation;
use crate::decode::{DecodeError, DecodeLimits};

const MAX_ITEMS: usize = 65_536;
const MAX_PROPERTIES: usize = 65_536;
const MAX_EXTENTS_PER_ITEM: usize = 4_096;
pub(super) const MAX_GRID_TILES: usize = 16_384;
const MAX_TRACKS: usize = 64;
const MAX_TRACK_SAMPLES: usize = 262_144;
const MAX_TABLE_ENTRIES: usize = 262_144;
const MAX_TOP_LEVEL_BOXES: usize = 4_096;
const MAX_AUX_URN_BYTES: usize = 1_024;
const MAX_MIME_CONTENT_TYPE_BYTES: usize = 1_024;

pub(super) const ALPHA_AUX_URN: &str = "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum IsobmffProbe {
    Avif,
    Heic,
    /// The `ftyp` box is truncated (`has_more == true` and `bytes.len() < declared_size`)
    /// and has not yet revealed a definitive `avif` brand.
    Incomplete,
    NotIsobmff,
}

#[cfg(test)]
thread_local! {
    pub(super) static BRANDS_SCANNED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Probes an ISOBMFF `ftyp` box, distinguishing a truncated prefix with only
/// generic `mif1`/`msf1`/`miaf` (or incomplete) brands from a complete box so
/// file and memory probing agree on long brand lists (>1,024 B).
pub(super) fn probe_isobmff_brand(bytes: &[u8], has_more: bool) -> IsobmffProbe {
    if bytes.len() < 8 || &bytes[4..8] != b"ftyp" {
        return IsobmffProbe::NotIsobmff;
    }
    if bytes.len() < 16 {
        return if has_more {
            IsobmffProbe::Incomplete
        } else {
            IsobmffProbe::NotIsobmff
        };
    }
    let size32 = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let (header_len, declared_size) = if size32 == 1 {
        if bytes.len() < 24 {
            return if has_more {
                IsobmffProbe::Incomplete
            } else {
                IsobmffProbe::NotIsobmff
            };
        }
        let Ok(large_bytes) = bytes[8..16].try_into() else {
            return IsobmffProbe::NotIsobmff;
        };
        let large = u64::from_be_bytes(large_bytes);
        if large < 24 {
            return IsobmffProbe::NotIsobmff;
        }
        (16_usize, usize::try_from(large).unwrap_or(usize::MAX))
    } else if size32 == 0 {
        (8_usize, if has_more { usize::MAX } else { bytes.len() })
    } else {
        let size = size32 as usize;
        if size < 16 {
            return IsobmffProbe::NotIsobmff;
        }
        (8_usize, size)
    };
    let inspect_end = declared_size
        .min(bytes.len())
        .min(super::MAX_FTYP_EXTENDED_PROBE_BYTES);
    let Some(major) = bytes.get(header_len..header_len + 4) else {
        return IsobmffProbe::NotIsobmff;
    };

    if is_avif_brand(major) {
        return IsobmffProbe::Avif;
    }
    let mut is_heic = is_heic_brand(major);
    let mut is_mif = matches!(major, b"mif1" | b"msf1" | b"miaf");

    let mut pos = header_len + 8;
    while pos + 4 <= inspect_end {
        #[cfg(test)]
        BRANDS_SCANNED.set(BRANDS_SCANNED.get() + 1);
        let brand = &bytes[pos..pos + 4];
        if is_avif_brand(brand) {
            return IsobmffProbe::Avif;
        } else if is_heic_brand(brand) {
            is_heic = true;
        } else if matches!(brand, b"mif1" | b"msf1") {
            is_mif = true;
        }
        pos += 4;
    }

    // AVIF always takes precedence so generic `mif1`/`miaf` brands never route
    // an AVIF file to HEIC. When the `ftyp` box is still truncated and no AVIF
    // brand has appeared yet, keep reading before committing to HEIC.
    if inspect_end < declared_size && (has_more || inspect_end < bytes.len()) {
        IsobmffProbe::Incomplete
    } else if is_heic || is_mif {
        IsobmffProbe::Heic
    } else {
        IsobmffProbe::NotIsobmff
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
    Aperture(CleanAperture),
    ImageExtents { width: u32, height: u32 },
    Color(ColorBox),
    ContentLightLevel(ContentLightLevel),
    MasteringDisplay(MasteringDisplay),
    Rotation(u8),
    Mirror(u8),
    AuxiliaryType(String),
    Av1Config(Av1Config),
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
    held_bytes: usize,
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
                b"iinf" => parse_iinf(child.payload, &mut items, &mut budget)?,
                b"iloc" => parse_iloc(child.payload, &mut locations, &mut budget)?,
                b"idat" => idat = Some(child.payload),
                b"iprp" => parse_iprp(
                    child.payload,
                    &mut properties,
                    &mut property_map,
                    &mut budget,
                )?,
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
            held_bytes: budget.used,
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
    ///
    /// INVARIANT: a file can list any number of them, and of references and entity groups,
    /// so they are never collected, which no check would count.
    pub(super) fn item_properties(&self, item_id: u32) -> impl Iterator<Item = &ItemProperty> {
        let indices = self.property_map.get(&item_id).into_iter().flatten();
        indices.filter_map(|&index| self.properties.get(index.checked_sub(1)?))
    }

    /// Resolves `ispe` width & height for `item_id`.
    pub(super) fn item_extents(&self, item_id: u32) -> Option<(u32, u32)> {
        self.item_properties(item_id).find_map(|prop| {
            if let ItemProperty::ImageExtents { width, height } = *prop {
                Some((width, height))
            } else {
                None
            }
        })
    }

    pub(super) fn item_clap(&self, item_id: u32) -> Option<CleanAperture> {
        self.item_properties(item_id).find_map(|prop| match prop {
            ItemProperty::Aperture(clap) => Some(*clap),
            _ => None,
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

    /// What the container takes: its tables, and a copy of every ICC profile.
    pub(super) const fn held_bytes(&self) -> usize {
        self.held_bytes
    }

    pub(super) fn item_clli(&self, item_id: u32) -> Option<ContentLightLevel> {
        self.item_properties(item_id).find_map(|prop| {
            if let ItemProperty::ContentLightLevel(clli) = *prop {
                Some(clli)
            } else {
                None
            }
        })
    }

    pub(super) fn item_mdcv(&self, item_id: u32) -> Option<MasteringDisplay> {
        self.item_properties(item_id).find_map(|prop| {
            if let ItemProperty::MasteringDisplay(mdcv) = *prop {
                Some(mdcv)
            } else {
                None
            }
        })
    }

    /// The `av1C` of `item_id`, if it has a valid one.
    pub(super) fn item_av1_config(&self, item_id: u32) -> Option<Av1Config> {
        self.item_properties(item_id).find_map(|prop| {
            if let ItemProperty::Av1Config(config) = *prop {
                Some(config)
            } else {
                None
            }
        })
    }

    pub(super) fn item_aux_urn(&self, item_id: u32) -> Option<&str> {
        self.item_properties(item_id).find_map(|prop| {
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

    /// Finds all item IDs that reference `target_id` with `ref_type`, in any order.
    pub(super) fn items_referencing(
        &self,
        ref_type: [u8; 4],
        target_id: u32,
    ) -> impl Iterator<Item = u32> {
        self.references
            .iter()
            .filter(move |((kind, _), targets)| *kind == ref_type && targets.contains(&target_id))
            .map(|(&(_, from_id), _)| from_id)
    }

    /// Finds the first auxiliary alpha item attached to `target_id`, plus whether the
    /// color item marks alpha as premultiplied via a `prem` reference.
    pub(super) fn find_alpha_item(&self, target_id: u32) -> Option<(u32, bool)> {
        let alpha_id = self
            .items_referencing(*b"auxl", target_id)
            .filter(|&aux_id| self.item_aux_urn(aux_id) == Some(ALPHA_AUX_URN))
            .min()?;
        let premultiplied = self
            .references_from(*b"prem", target_id)
            .contains(&alpha_id);
        Some((alpha_id, premultiplied))
    }

    /// Finds the first EXIF and XMP metadata items referencing `target_id` via `cdsc`.
    pub(super) fn find_metadata_items(&self, target_id: u32) -> (Option<u32>, Option<u32>) {
        let mut exif_id = None;
        let mut xmp_id = None;
        let keep_first = |first: &mut Option<u32>, id: u32| {
            *first = Some(first.map_or(id, |first| first.min(id)));
        };
        for id in self.items_referencing(*b"cdsc", target_id) {
            let Some(info) = self.item_info(id) else {
                continue;
            };
            if info.item_type == *b"Exif" {
                keep_first(&mut exif_id, id);
            } else if info.item_type == *b"mime"
                && info
                    .content_type
                    .as_deref()
                    .is_some_and(|ct| ct.eq_ignore_ascii_case("application/rdf+xml"))
            {
                keep_first(&mut xmp_id, id);
            }
        }
        (exif_id, xmp_id)
    }

    /// The payload of `item_id` in place. `None` if it is not one piece of the
    /// file, so nothing is ever copied.
    pub(super) fn item_slice(&self, item_id: u32) -> Option<&'a [u8]> {
        let location = self.locations.get(&item_id)?;
        let source = match location.construction_method {
            0 => self.file,
            1 => self.idat?,
            _ => return None,
        };
        let [extent] = location.extents.as_slice() else {
            return None;
        };
        let start = usize::try_from(location.base_offset.checked_add(extent.offset)?).ok()?;
        source
            .get(start..)?
            .get(..usize::try_from(extent.length).ok()?)
    }

    /// The length that `iloc` gives an item.
    #[cfg_attr(not(feature = "heic"), allow(dead_code))]
    pub(super) fn item_len(&self, item_id: u32) -> usize {
        let extents = self.locations.get(&item_id).map(|item| &item.extents);
        let lengths = extents.into_iter().flatten().map(|extent| extent.length);
        usize::try_from(lengths.fold(0, u64::saturating_add)).unwrap_or(usize::MAX)
    }

    pub(super) const fn file_len(&self) -> usize {
        self.file.len()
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
            return Err(format_err(format!(
                "unsupported AVIF grid version {version}"
            )));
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

/// [`AvifContainer::items_referencing`] as `libheif` finds them, which can be others in a crafted
/// file. It takes the last `meta` box and the first `iref` box in it, and reads one reference right
/// after the other, whatever the size of its box is. An item comes once for each of its references,
/// of which `libheif` allows 1,000.
#[cfg_attr(not(feature = "heic"), allow(dead_code))]
pub(super) fn items_referencing_like_libheif(
    file: &[u8],
    ref_type: [u8; 4],
    target_id: u32,
) -> impl Iterator<Item = u32> {
    let boxes = |bytes, kind| {
        let boxes = BoxIter::new(bytes).map_while(Result::ok);
        boxes.filter(move |child| child.box_type == kind)
    };
    let meta = boxes(file, *b"meta").last();
    let references = meta
        .and_then(|meta| boxes(meta.payload.get(4..)?, *b"iref").next())
        .map_or(&[][..], |references| references.payload);
    let mut c = Cursor::new(references);
    let has_long_ids = c.full_box_header().is_ok_and(|(version, _)| version > 0);
    let read_id = move |c: &mut Cursor<'_>| {
        if has_long_ids {
            c.u32()
        } else {
            c.u16().map(u32::from)
        }
    };
    let mut read_reference = move || {
        let size = c.u32()?;
        let kind = c.fourcc()?;
        if size == 1 {
            c.take(8)?;
        }
        if kind == *b"uuid" {
            c.take(16)?;
        }
        let from_id = read_id(&mut c)?;
        let mut is_found = false;
        for _ in 0..c.u16()? {
            is_found |= read_id(&mut c)? == target_id;
        }
        Ok::<_, DecodeError>((is_found && kind == ref_type).then_some(from_id))
    };
    std::iter::from_fn(move || read_reference().ok()).flatten()
}

/// Strips the 4-byte ISO/IEC 23008-12 `exif_tiff_header_offset` prefix from an
/// ISOBMFF `Exif` item payload and returns the raw TIFF bytes.
pub(super) fn strip_isobmff_exif_header(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < 4 {
        return None;
    }
    let offset =
        usize::try_from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])).ok()?;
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

    fn i16(&mut self) -> Result<i16, DecodeError> {
        let b = self.take(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, DecodeError> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, DecodeError> {
        let b = self.take(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, DecodeError> {
        let b = self.take(8)?;
        Ok(u64::from_be_bytes(b.try_into().expect("eight bytes")))
    }

    fn i64(&mut self) -> Result<i64, DecodeError> {
        let b = self.take(8)?;
        Ok(i64::from_be_bytes(b.try_into().expect("eight bytes")))
    }

    fn fourcc(&mut self) -> Result<[u8; 4], DecodeError> {
        let b = self.take(4)?;
        Ok([b[0], b[1], b[2], b[3]])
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

    fn cstring_bytes(&mut self) -> &'a [u8] {
        let end = self.0.iter().position(|&b| b == 0).unwrap_or(self.0.len());
        let slice = &self.0[..end];
        self.0 = if end < self.0.len() {
            &self.0[end + 1..]
        } else {
            &[]
        };
        slice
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

fn parse_iinf(
    payload: &[u8],
    items: &mut HashMap<u32, ItemInfo>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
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
        let _item_name = ic.cstring_bytes();
        let content_type = if item_type == *b"mime" && !ic.0.is_empty() {
            let raw = ic.cstring_bytes();
            Some(alloc_lossy_string(
                raw,
                MAX_MIME_CONTENT_TYPE_BYTES,
                budget,
            )?)
        } else {
            None
        };
        let info = ItemInfo {
            item_type,
            content_type,
        };
        if let Some(replaced) = insert_charged(items, item_id, info, budget)? {
            budget.refund(replaced.content_type.map_or(0, |text| text.capacity()));
        }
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

    /// Checks a buffer that grows, which holds its old copy meanwhile, and charges what it
    /// has in the end.
    fn charge_growth(&mut self, old_bytes: usize, new_bytes: usize) -> Result<(), DecodeError> {
        self.charge(new_bytes)?;
        self.refund(old_bytes);
        Ok(())
    }

    /// INVARIANT: what is charged in the end is what the container holds, which others
    /// count beside it, so whatever is dropped goes back
    /// (`replaced_container_tables_are_not_counted`).
    const fn refund(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }
}

fn reserve_vec<T>(
    vec: &mut Vec<T>,
    additional: usize,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    if vec.capacity().saturating_sub(vec.len()) >= additional {
        return Ok(());
    }
    let prev_cap = vec.capacity();
    let min_new_cap = vec
        .len()
        .checked_add(additional)
        .ok_or(DecodeError::SizeOverflow)?;
    let est_new_cap = prev_cap.saturating_mul(2).max(min_new_cap);
    let new_bytes = est_new_cap
        .checked_mul(size_of::<T>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge_growth(prev_cap * size_of::<T>(), new_bytes)?;
    vec.try_reserve(additional)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: new_bytes,
            source,
        })?;
    let actual_cap = vec.capacity();
    if actual_cap > est_new_cap {
        let extra = (actual_cap - est_new_cap)
            .checked_mul(size_of::<T>())
            .ok_or(DecodeError::SizeOverflow)?;
        budget.charge(extra)?;
    }
    Ok(())
}

fn reserve_map_entry<K: Eq + std::hash::Hash, V>(
    map: &mut HashMap<K, V>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    if map.len() < map.capacity() {
        return Ok(());
    }
    let old_bytes = map_bytes(map);
    let new_bytes = old_bytes
        .checked_mul(2)
        .ok_or(DecodeError::SizeOverflow)?
        .max(4 * map_slot_bytes::<K, V>());
    budget.charge_growth(old_bytes, new_bytes)?;
    map.try_reserve(1)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: new_bytes,
            source,
        })?;
    if let Some(more) = map_bytes(map).checked_sub(new_bytes) {
        budget.charge(more)?;
    }
    Ok(())
}

/// Inserts an entry and returns the one that it replaces.
///
/// INVARIANT: `HashMap::insert` grows a full map also for a key that it has, so such an entry is
/// replaced in its place (`a_full_container_table_does_not_grow_for_a_known_item`).
fn insert_charged<K: Eq + std::hash::Hash, V>(
    map: &mut HashMap<K, V>,
    key: K,
    value: V,
    budget: &mut MetaBudget,
) -> Result<Option<V>, DecodeError> {
    if let Some(known) = map.get_mut(&key) {
        return Ok(Some(std::mem::replace(known, value)));
    }
    reserve_map_entry(map, budget)?;
    Ok(map.insert(key, value))
}

/// `hashbrown` stores `(K, V)` and a control tag of one byte in each slot.
const fn map_slot_bytes<K, V>() -> usize {
    size_of::<(K, V)>() + 1
}

/// What a map allocates, apart from a few bytes. It keeps one of eight slots empty.
fn map_bytes<K, V>(map: &HashMap<K, V>) -> usize {
    let slots = match map.capacity() {
        0 => 0,
        capacity @ 1..8 => capacity + 1,
        capacity => capacity.div_ceil(7).saturating_mul(8),
    };
    slots.saturating_mul(map_slot_bytes::<K, V>())
}

fn alloc_lossy_string(
    bytes: &[u8],
    max_bytes: usize,
    budget: &mut MetaBudget,
) -> Result<String, DecodeError> {
    let capped = &bytes[..bytes.len().min(max_bytes)];
    let worst_case_utf8 = capped
        .len()
        .checked_mul(3)
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(worst_case_utf8)?;
    let text = String::from_utf8_lossy(capped);
    let mut out = String::new();
    out.try_reserve_exact(text.len())
        .map_err(|source| DecodeError::ScratchAllocation {
            required: text.len(),
            source,
        })?;
    out.push_str(&text);
    drop(text);
    budget.refund(worst_case_utf8.saturating_sub(out.capacity()));
    Ok(out)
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
    let extent_bytes =
        usize::from(index_size) + usize::from(offset_size) + usize::from(length_size);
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
        extents.try_reserve_exact(extent_count).map_err(|source| {
            DecodeError::ScratchAllocation {
                required: alloc_bytes,
                source,
            }
        })?;
        for _ in 0..extent_count {
            if (version == 1 || version == 2) && index_size > 0 {
                let _extent_index = c.uint_n(index_size)?;
            }
            let offset = c.uint_n(offset_size)?;
            let length = c.uint_n(length_size)?;
            extents.push(ItemExtent { offset, length });
        }
        let location = ItemLocation {
            construction_method,
            base_offset,
            extents,
        };
        if let Some(replaced) = insert_charged(locations, item_id, location, budget)? {
            budget.refund(size_of_val(replaced.extents.as_slice()));
        }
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
            b"ipco" => parse_ipco(child.payload, properties, budget)?,
            b"ipma" => parse_ipma(child.payload, property_map, budget)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_ipco(
    payload: &[u8],
    properties: &mut Vec<ItemProperty>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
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
            b"colr" => parse_colr_box(child.payload, budget)?
                .map_or(ItemProperty::Unknown, ItemProperty::Color),
            b"clli" => ItemProperty::ContentLightLevel(parse_clli_box(child.payload)?),
            b"mdcv" => ItemProperty::MasteringDisplay(parse_mdcv_box(child.payload)?),
            b"irot" => {
                let mut c = Cursor::new(child.payload);
                ItemProperty::Rotation(c.u8()? & 0x03)
            }
            b"imir" => {
                let mut c = Cursor::new(child.payload);
                ItemProperty::Mirror(c.u8()? & 0x01)
            }
            b"clap" => ItemProperty::Aperture(parse_clap(child.payload)?),
            b"auxC" => ItemProperty::AuxiliaryType(parse_aux_type_box(child.payload, budget)?),
            // Only memory checks read it, so a broken one does not fail the file.
            b"av1C" => {
                parse_av1c(child.payload).map_or(ItemProperty::Unknown, ItemProperty::Av1Config)
            }
            _ => ItemProperty::Unknown,
        };
        reserve_vec(properties, 1, budget)?;
        properties.push(prop);
    }
    Ok(())
}

fn parse_colr_box(
    payload: &[u8],
    budget: &mut MetaBudget,
) -> Result<Option<ColorBox>, DecodeError> {
    let mut c = Cursor::new(payload);
    let kind = c.take(4)?;
    match kind {
        b"nclx" => {
            let primaries = c.u16()?;
            let transfer = c.u16()?;
            let matrix = c.u16()?;
            let full_range = (c.u8()? & 0x80) != 0;
            Ok(Some(ColorBox::Nclx(NclxColor {
                primaries,
                transfer,
                matrix,
                full_range,
            })))
        }
        b"rICC" | b"prof" => {
            budget.charge(c.0.len())?;
            let mut icc = Vec::new();
            icc.try_reserve_exact(c.0.len())
                .map_err(|source| DecodeError::ScratchAllocation {
                    required: c.0.len(),
                    source,
                })?;
            icc.extend_from_slice(c.0);
            Ok(Some(ColorBox::Icc(icc)))
        }
        _ => Ok(None),
    }
}

fn parse_clli_box(payload: &[u8]) -> Result<ContentLightLevel, DecodeError> {
    let mut c = Cursor::new(payload);
    Ok(ContentLightLevel {
        max_cll: c.u16()?,
        max_fall: c.u16()?,
    })
}

fn parse_mdcv_box(payload: &[u8]) -> Result<MasteringDisplay, DecodeError> {
    let mut c = Cursor::new(payload);
    // 6x u16 primaries + 2x u16 white point = 16 bytes before max_luminance.
    let _ = c.take(16)?;
    let max_luminance = c.u32()?;
    let _min_luminance = c.u32()?;
    Ok(MasteringDisplay { max_luminance })
}

fn parse_aux_type_box(payload: &[u8], budget: &mut MetaBudget) -> Result<String, DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let raw = c.cstring_bytes();
    alloc_lossy_string(raw, MAX_AUX_URN_BYTES, budget)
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
        if !property_map.contains_key(&item_id) {
            reserve_map_entry(property_map, budget)?;
        }
        let list = property_map.entry(item_id).or_default();
        reserve_vec(list, assoc_count, budget)?;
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
        let key = (child.box_type, from_id);
        if !references.contains_key(&key) {
            reserve_map_entry(references, budget)?;
        }
        let entry = references.entry(key).or_default();
        reserve_vec(entry, ref_count, budget)?;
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
        if count.checked_mul(4).is_none_or(|needed| needed > c.0.len()) {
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
        reserve_vec(alt_groups, 1, budget)?;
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

// ---------------------------------------------------------------------------
// ISOBMFF `moov` / `trak` image sequence parser (AVIS / `msf1`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Av1Config {
    pub(super) seq_profile: u8,
    pub(super) bit_depth: u8,
    pub(super) monochrome: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CleanAperture {
    pub(super) width_n: u32,
    pub(super) width_d: u32,
    pub(super) height_n: u32,
    pub(super) height_d: u32,
    pub(super) horiz_off_n: i32,
    pub(super) horiz_off_d: u32,
    pub(super) vert_off_n: i32,
    pub(super) vert_off_d: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct TrackSample {
    /// Byte offset of the AV1 temporal unit within the file.
    pub(super) offset: usize,
    /// Byte length of the AV1 temporal unit within the file.
    pub(super) size: usize,
    /// Decode timestamp (DTS) in track `timescale` units.
    pub(super) dts: i64,
    /// Presentation timestamp (PTS = DTS + `ctts_offset`) in track `timescale` units.
    pub(super) pts: i64,
    /// Resolved display duration in track `timescale` units.
    pub(super) duration: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TrackRepeat {
    /// No `elst` box present; use default AVIS looping.
    Default,
    /// `elst` present without repeat flag (`flags & 1 == 0`); play once.
    Once,
    /// `elst` present with repeat flag and unbounded/zero duration.
    Infinite,
    /// `elst` present with repeat flag and finite total play count (`>= 1`).
    TotalPlays(u32),
}

#[derive(Clone, Debug)]
pub(super) struct AvisTrack {
    pub(super) track_id: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) timescale: u32,
    pub(super) orientation: Orientation,
    pub(super) av1_config: Option<Av1Config>,
    pub(super) nclx: Option<NclxColor>,
    pub(super) icc: Option<Vec<u8>>,
    pub(super) clli: Option<ContentLightLevel>,
    pub(super) mdcv: Option<MasteringDisplay>,
    pub(super) clap: Option<CleanAperture>,
    pub(super) repeat: TrackRepeat,
    pub(super) samples: Vec<TrackSample>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Crop {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl Crop {
    pub(super) fn resolve(width: u32, height: u32, clap: Option<CleanAperture>) -> Self {
        clap.and_then(|c| c.crop(width, height)).unwrap_or(Self {
            x: 0,
            y: 0,
            width,
            height,
        })
    }
}

impl CleanAperture {
    fn crop(self, width: u32, height: u32) -> Option<Crop> {
        // Keep the half-pixel center exact until the signed offset has been added.
        fn origin(full: u32, size: u32, n: i32, d: u32) -> Option<u32> {
            let margin = full.checked_sub(size)?;
            let numerator = i128::from(margin) * i128::from(d) + 2 * i128::from(n);
            let denominator = 2 * i128::from(d);
            if size == 0 || d == 0 || numerator % denominator != 0 {
                return None;
            }
            let start = u32::try_from(numerator / denominator).ok()?;
            (start <= margin).then_some(start)
        }
        if self.width_n.checked_rem(self.width_d)? != 0
            || self.height_n.checked_rem(self.height_d)? != 0
        {
            return None;
        }
        let w = self.width_n / self.width_d;
        let h = self.height_n / self.height_d;
        Some(Crop {
            x: origin(width, w, self.horiz_off_n, self.horiz_off_d)?,
            y: origin(height, h, self.vert_off_n, self.vert_off_d)?,
            width: w,
            height: h,
        })
    }
}

impl AvisTrack {
    /// What the track takes: its ICC profile and its table of samples.
    pub(super) fn held_bytes(&self) -> usize {
        let samples = size_of_val(self.samples.as_slice());
        samples.saturating_add(self.icc.as_ref().map_or(0, Vec::len))
    }

    pub(super) fn expected_extents(&self) -> Option<(u32, u32)> {
        (self.width > 0 && self.height > 0).then_some((self.width, self.height))
    }
}

#[derive(Clone, Debug)]
pub(super) struct AvisSequence {
    pub(super) color_track: AvisTrack,
    pub(super) alpha_track: Option<AvisTrack>,
    pub(super) alpha_premultiplied: bool,
    pub(super) has_meta_primary: bool,
}

/// Fast zero-allocation top-level scan checking whether an in-memory ISOBMFF
/// payload contains a `moov` box.
pub(super) fn has_moov_box(bytes: &[u8]) -> bool {
    for box_slice in BoxIter::new(bytes).take(MAX_TOP_LEVEL_BOXES) {
        match box_slice {
            Ok(b) if b.box_type == *b"moov" => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
    }
    false
}

/// Fast seek-based top-level box scan on an open file so static single-frame
/// `.avif` files skip reading `mdat` completely during animation probing.
/// Always restores the file's original cursor position before returning.
pub(super) fn file_has_moov_box(file: &mut File, path: &Path) -> Result<bool, DecodeError> {
    let read_err = |source| DecodeError::Read {
        path: path.to_owned(),
        source,
    };
    let saved_pos = file.stream_position().map_err(read_err)?;
    let file_len = file.metadata().map_err(read_err)?.len();
    let mut offset = 0_u64;
    let mut found = false;

    for _ in 0..MAX_TOP_LEVEL_BOXES {
        if offset.saturating_add(8) > file_len {
            break;
        }
        file.seek(SeekFrom::Start(offset)).map_err(read_err)?;
        let mut header = [0_u8; 8];
        if file.read_exact(&mut header).is_err() {
            break;
        }
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let box_type = [header[4], header[5], header[6], header[7]];
        if box_type == *b"moov" {
            found = true;
            break;
        }
        let total_len = match size32 {
            0 => break,
            1 => {
                if offset.saturating_add(16) > file_len {
                    break;
                }
                let mut large = [0_u8; 8];
                if file.read_exact(&mut large).is_err() {
                    break;
                }
                let size64 = u64::from_be_bytes(large);
                if size64 < 16 {
                    break;
                }
                size64
            }
            n if n < 8 => break,
            n => u64::from(n),
        };
        let Some(next) = offset.checked_add(total_len) else {
            break;
        };
        if next > file_len {
            break;
        }
        offset = next;
    }

    file.seek(SeekFrom::Start(saved_pos)).map_err(read_err)?;
    Ok(found)
}

/// Fast zero-allocation check for whether a top-level `meta` box defines a
/// primary still item (`pitm`).
pub(super) fn has_meta_primary_item(bytes: &[u8]) -> bool {
    for box_slice in BoxIter::new(bytes).take(MAX_TOP_LEVEL_BOXES) {
        let Ok(b) = box_slice else {
            return false;
        };
        if b.box_type != *b"meta" {
            continue;
        }
        if b.payload.len() < 4 {
            return false;
        }
        for child in BoxIter::new(&b.payload[4..]) {
            let Ok(c) = child else {
                return false;
            };
            if c.box_type == *b"pitm" {
                return true;
            }
        }
        return false;
    }
    false
}

impl AvisSequence {
    /// What the tracks take.
    pub(super) fn held_bytes(&self) -> usize {
        let alpha = self.alpha_track.as_ref().map_or(0, AvisTrack::held_bytes);
        self.color_track.held_bytes().saturating_add(alpha)
    }

    /// Parses an ISOBMFF `moov` AV1 image sequence (`.avis` / `msf1`) if present.
    /// Returns `Ok(None)` if the file has no `moov` box or no primary `pict` AV1 track.
    pub(super) fn parse(bytes: &[u8], limits: DecodeLimits) -> Result<Option<Self>, DecodeError> {
        let mut moov_payload: Option<&[u8]> = None;
        for box_slice in BoxIter::new(bytes) {
            let box_slice = box_slice?;
            if box_slice.box_type == *b"moov" {
                moov_payload = Some(box_slice.payload);
                break;
            }
        }
        let Some(moov_payload) = moov_payload else {
            return Ok(None);
        };

        let mut budget = MetaBudget::new(limits.memory_ceiling_bytes);
        let mut parsed_tracks = Vec::new();
        for child in BoxIter::new(moov_payload) {
            let child = child?;
            if child.box_type == *b"trak" {
                if parsed_tracks.len() >= MAX_TRACKS {
                    return Err(format_err("AVIS moov track count exceeds limit"));
                }
                if let Some(track) = parse_trak(child.payload, bytes.len(), &mut budget)? {
                    parsed_tracks.push(track);
                }
            }
        }

        let Some(color_pos) = parsed_tracks.iter().position(|t| {
            t.handler_type == *b"pict"
                && t.tref_auxl.is_empty()
                && t.aux_urn.as_deref() != Some(ALPHA_AUX_URN)
        }) else {
            return Ok(None);
        };
        let color_parsed = parsed_tracks.remove(color_pos);
        let color_id = color_parsed.track.track_id;

        let alpha_pos = parsed_tracks.iter().position(|t| {
            t.tref_auxl.contains(&color_id) && t.aux_urn.as_deref() == Some(ALPHA_AUX_URN)
        });
        let (alpha_track, alpha_premultiplied) = if let Some(pos) = alpha_pos {
            let alpha_parsed = parsed_tracks.remove(pos);
            let mut alpha = alpha_parsed.track;
            // Nothing uses a profile of the alpha.
            alpha.icc = None;
            if alpha.samples.len() != color_parsed.track.samples.len() {
                return Err(format_err(format!(
                    "AVIS alpha track has {} samples, expected {}",
                    alpha.samples.len(),
                    color_parsed.track.samples.len()
                )));
            }
            if alpha.width > 0
                && alpha.height > 0
                && color_parsed.track.width > 0
                && color_parsed.track.height > 0
                && (alpha.width != color_parsed.track.width
                    || alpha.height != color_parsed.track.height)
            {
                return Err(format_err(
                    "AVIS alpha track dimensions do not match color track",
                ));
            }
            let prem = color_parsed.tref_prem.contains(&alpha.track_id);
            (Some(alpha), prem)
        } else {
            (None, false)
        };

        Ok(Some(Self {
            color_track: color_parsed.track,
            alpha_track,
            alpha_premultiplied,
            has_meta_primary: has_meta_primary_item(bytes),
        }))
    }
}

struct ParsedTrack {
    handler_type: [u8; 4],
    tref_auxl: Vec<u32>,
    tref_prem: Vec<u32>,
    aux_urn: Option<String>,
    track: AvisTrack,
}

#[derive(Clone, Copy)]
struct TkhdInfo {
    track_id: u32,
    duration: u64,
    unbounded_duration: bool,
    orientation: Orientation,
    width: u32,
    height: u32,
}

#[derive(Clone, Copy)]
struct ElstInfo {
    repeat: bool,
    segment_duration_sum: u64,
}

#[derive(Clone, Copy)]
struct SttsEntry {
    sample_count: u32,
    sample_delta: u32,
}

#[derive(Clone, Copy)]
struct CttsEntry {
    sample_count: u32,
    sample_offset: i64,
}

#[derive(Clone, Copy)]
struct StscEntry {
    first_chunk: u32,
    samples_per_chunk: u32,
}

enum SampleSizes {
    Constant { size: u32, count: usize },
    Variable(Vec<u32>),
}

impl SampleSizes {
    fn len(&self) -> usize {
        match self {
            Self::Constant { count, .. } => *count,
            Self::Variable(v) => v.len(),
        }
    }

    fn get(&self, index: usize) -> u32 {
        match self {
            Self::Constant { size, .. } => *size,
            Self::Variable(v) => v[index],
        }
    }
}

struct Av01SampleEntry {
    width: u16,
    height: u16,
    av1_config: Option<Av1Config>,
    nclx: Option<NclxColor>,
    icc: Option<Vec<u8>>,
    clli: Option<ContentLightLevel>,
    mdcv: Option<MasteringDisplay>,
    clap: Option<CleanAperture>,
    aux_urn: Option<String>,
}

struct ParsedStbl {
    entry: Av01SampleEntry,
    samples: Vec<TrackSample>,
}

fn parse_trak(
    payload: &[u8],
    file_len: usize,
    budget: &mut MetaBudget,
) -> Result<Option<ParsedTrack>, DecodeError> {
    let mut tkhd: Option<TkhdInfo> = None;
    let mut tref_auxl = Vec::new();
    let mut tref_prem = Vec::new();
    let mut elst: Option<ElstInfo> = None;
    let mut mdia_payload: Option<&[u8]> = None;

    for child in BoxIter::new(payload) {
        let child = child?;
        match &child.box_type {
            b"tkhd" => tkhd = Some(parse_tkhd(child.payload)?),
            b"tref" => parse_tref(child.payload, &mut tref_auxl, &mut tref_prem, budget)?,
            b"edts" => {
                if let Some(parsed_elst) = parse_edts(child.payload)? {
                    elst = Some(parsed_elst);
                }
            }
            b"mdia" => mdia_payload = Some(child.payload),
            _ => {}
        }
    }

    let Some(mdia_payload) = mdia_payload else {
        return Ok(None);
    };

    // Inspect handler first so non-image tracks (e.g., audio) are skipped cleanly.
    let mut handler_type: Option<[u8; 4]> = None;
    let mut timescale: Option<u32> = None;
    let mut minf_payload: Option<&[u8]> = None;
    for child in BoxIter::new(mdia_payload) {
        let child = child?;
        match &child.box_type {
            b"hdlr" => handler_type = Some(parse_hdlr(child.payload)?),
            b"mdhd" => timescale = Some(parse_mdhd(child.payload)?),
            b"minf" => minf_payload = Some(child.payload),
            _ => {}
        }
    }

    let Some(handler_type) = handler_type else {
        return Ok(None);
    };
    if !matches!(&handler_type, b"pict" | b"auxv") {
        return Ok(None);
    }

    let tkhd = tkhd.ok_or_else(|| format_err("AVIS track missing tkhd box"))?;
    let timescale = timescale.ok_or_else(|| format_err("AVIS track missing mdhd box"))?;
    if timescale == 0 {
        return Err(format_err("AVIS track mdhd timescale is zero"));
    }
    let minf_payload = minf_payload.ok_or_else(|| format_err("AVIS track missing minf box"))?;

    let mut stbl_payload: Option<&[u8]> = None;
    for child in BoxIter::new(minf_payload) {
        let child = child?;
        if child.box_type == *b"stbl" {
            stbl_payload = Some(child.payload);
            break;
        }
    }
    let stbl_payload = stbl_payload.ok_or_else(|| format_err("AVIS track missing stbl box"))?;
    let Some(stbl) = parse_stbl(stbl_payload, file_len, budget)? else {
        return Ok(None);
    };

    let (width, height) = if stbl.entry.width > 0 && stbl.entry.height > 0 {
        (u32::from(stbl.entry.width), u32::from(stbl.entry.height))
    } else {
        (tkhd.width, tkhd.height)
    };
    let repeat = resolve_track_repeat(elst, tkhd);

    Ok(Some(ParsedTrack {
        handler_type,
        tref_auxl,
        tref_prem,
        aux_urn: stbl.entry.aux_urn,
        track: AvisTrack {
            track_id: tkhd.track_id,
            width,
            height,
            timescale,
            orientation: tkhd.orientation,
            av1_config: stbl.entry.av1_config,
            nclx: stbl.entry.nclx,
            icc: stbl.entry.icc,
            clli: stbl.entry.clli,
            mdcv: stbl.entry.mdcv,
            clap: stbl.entry.clap,
            repeat,
            samples: stbl.samples,
        },
    }))
}

fn parse_stbl(
    stbl_payload: &[u8],
    file_len: usize,
    budget: &mut MetaBudget,
) -> Result<Option<ParsedStbl>, DecodeError> {
    let mut sample_entry: Option<Av01SampleEntry> = None;
    let mut stts: Option<Vec<SttsEntry>> = None;
    let mut ctts: Option<Vec<CttsEntry>> = None;
    let mut stsc: Option<Vec<StscEntry>> = None;
    let mut sizes: Option<SampleSizes> = None;
    let mut chunk_offsets: Option<Vec<u64>> = None;

    for child in BoxIter::new(stbl_payload) {
        let child = child?;
        match &child.box_type {
            b"stsd" => sample_entry = parse_stsd(child.payload, budget)?,
            b"stts" => stts = Some(parse_stts(child.payload, budget)?),
            b"ctts" => ctts = Some(parse_ctts(child.payload, budget)?),
            b"stsc" => stsc = Some(parse_stsc(child.payload, budget)?),
            b"stsz" => sizes = Some(parse_stsz(child.payload, budget)?),
            b"stz2" => sizes = Some(parse_stz2(child.payload, budget)?),
            b"stco" => chunk_offsets = Some(parse_stco(child.payload, false, budget)?),
            b"co64" => chunk_offsets = Some(parse_stco(child.payload, true, budget)?),
            _ => {}
        }
    }

    let Some(entry) = sample_entry else {
        // Non-AV1 image track (e.g., HEVC or unsupported codec); ignore cleanly.
        return Ok(None);
    };
    let sizes = sizes.ok_or_else(|| format_err("AVIS track missing stsz/stz2 box"))?;
    let stts = stts.ok_or_else(|| format_err("AVIS track missing stts box"))?;
    let stsc = stsc.ok_or_else(|| format_err("AVIS track missing stsc box"))?;
    let chunk_offsets =
        chunk_offsets.ok_or_else(|| format_err("AVIS track missing stco/co64 box"))?;
    let samples = build_track_samples(
        &sizes,
        &stts,
        ctts.as_deref(),
        &stsc,
        &chunk_offsets,
        file_len,
        budget,
    )?;
    Ok(Some(ParsedStbl { entry, samples }))
}

fn parse_tkhd(payload: &[u8]) -> Result<TkhdInfo, DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, _) = c.full_box_header()?;
    let (track_id, duration, unbounded_duration) = match version {
        0 => {
            let _creation_time = c.u32()?;
            let _modification_time = c.u32()?;
            let track_id = c.u32()?;
            let _reserved = c.u32()?;
            let duration = c.u32()?;
            (track_id, u64::from(duration), duration == u32::MAX)
        }
        1 => {
            let _creation_time = c.u64()?;
            let _modification_time = c.u64()?;
            let track_id = c.u32()?;
            let _reserved = c.u32()?;
            let duration = c.u64()?;
            (track_id, duration, duration == u64::MAX)
        }
        other => {
            return Err(format_err(format!("unsupported AVIS tkhd version {other}")));
        }
    };
    let _reserved = c.take(8)?;
    let _layer = c.i16()?;
    let _alternate_group = c.i16()?;
    let _volume = c.i16()?;
    let _reserved2 = c.u16()?;
    let mut matrix = [0_i32; 9];
    for elem in &mut matrix {
        *elem = c.i32()?;
    }
    let width_fp = c.u32()?;
    let height_fp = c.u32()?;
    let orientation = orientation_from_tkhd_matrix(&matrix);
    Ok(TkhdInfo {
        track_id,
        duration,
        unbounded_duration,
        orientation,
        width: width_fp >> 16,
        height: height_fp >> 16,
    })
}

/// Converts an ISO/IEC 14496-12 `tkhd` 3×3 transformation matrix
/// `[a, b, u, c, d, v, tx, ty, w]` (row-vector convention: `x' = a*x + c*y + tx`,
/// `y' = b*x + d*y + ty`) into the matching D4 [`Orientation`].
fn orientation_from_tkhd_matrix(matrix: &[i32; 9]) -> Orientation {
    let a = matrix[0];
    let b = matrix[1];
    let c = matrix[3];
    let d = matrix[4];
    if b == 0 && c == 0 && a != 0 && d != 0 {
        match (a > 0, d > 0) {
            (true, true) => Orientation::Identity,
            (false, true) => Orientation::FlipHorizontal,
            (true, false) => Orientation::FlipVertical,
            (false, false) => Orientation::Rotate180,
        }
    } else if a == 0 && d == 0 && b != 0 && c != 0 {
        match (b > 0, c > 0) {
            (true, false) => Orientation::Rotate90,
            (false, true) => Orientation::Rotate270,
            (true, true) => Orientation::Transpose,
            (false, false) => Orientation::Transverse,
        }
    } else {
        Orientation::Identity
    }
}

fn parse_tref(
    payload: &[u8],
    auxl: &mut Vec<u32>,
    prem: &mut Vec<u32>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    for child in BoxIter::new(payload) {
        let child = child?;
        let target = match &child.box_type {
            b"auxl" => &mut *auxl,
            b"prem" => &mut *prem,
            _ => continue,
        };
        if child.payload.len() % 4 != 0 {
            return Err(format_err(
                "AVIS tref reference box length not multiple of 4",
            ));
        }
        let count = child.payload.len() / 4;
        if count > MAX_TRACKS || target.len().saturating_add(count) > MAX_TRACKS {
            return Err(format_err("AVIS tref reference count exceeds limit"));
        }
        let alloc_bytes = count
            .checked_mul(size_of::<u32>())
            .ok_or(DecodeError::SizeOverflow)?;
        budget.charge(alloc_bytes)?;
        target
            .try_reserve(count)
            .map_err(|source| DecodeError::ScratchAllocation {
                required: alloc_bytes,
                source,
            })?;
        let mut c = Cursor::new(child.payload);
        for _ in 0..count {
            target.push(c.u32()?);
        }
    }
    Ok(())
}

fn parse_edts(payload: &[u8]) -> Result<Option<ElstInfo>, DecodeError> {
    for child in BoxIter::new(payload) {
        let child = child?;
        if child.box_type != *b"elst" {
            continue;
        }
        let mut c = Cursor::new(child.payload);
        let (version, flags) = c.full_box_header()?;
        let entry_bytes = match version {
            0 => 12_usize,
            1 => 20_usize,
            other => {
                return Err(format_err(format!("unsupported AVIS elst version {other}")));
            }
        };
        let entry_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
        if entry_count > MAX_TABLE_ENTRIES {
            return Err(format_err("AVIS elst entry count exceeds limit"));
        }
        if entry_count
            .checked_mul(entry_bytes)
            .is_none_or(|needed| needed > c.0.len())
        {
            return Err(format_err("AVIS elst entries truncated"));
        }
        let mut segment_duration_sum = 0_u64;
        for _ in 0..entry_count {
            let (seg_dur, _media_time) = if version == 0 {
                (u64::from(c.u32()?), i64::from(c.i32()?))
            } else {
                (c.u64()?, c.i64()?)
            };
            let _media_rate_int = c.i16()?;
            let _media_rate_frac = c.i16()?;
            segment_duration_sum = segment_duration_sum
                .checked_add(seg_dur)
                .ok_or(DecodeError::SizeOverflow)?;
        }
        return Ok(Some(ElstInfo {
            repeat: (flags & 1) != 0,
            segment_duration_sum,
        }));
    }
    Ok(None)
}

fn resolve_track_repeat(elst: Option<ElstInfo>, tkhd: TkhdInfo) -> TrackRepeat {
    let Some(elst) = elst else {
        return TrackRepeat::Default;
    };
    if !elst.repeat {
        return TrackRepeat::Once;
    }
    if tkhd.unbounded_duration || tkhd.duration == 0 || elst.segment_duration_sum == 0 {
        return TrackRepeat::Infinite;
    }
    let plays = tkhd.duration.div_ceil(elst.segment_duration_sum).max(1);
    TrackRepeat::TotalPlays(u32::try_from(plays).unwrap_or(u32::MAX))
}

fn parse_mdhd(payload: &[u8]) -> Result<u32, DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, _) = c.full_box_header()?;
    match version {
        0 => {
            let _creation = c.u32()?;
            let _modification = c.u32()?;
            let timescale = c.u32()?;
            let _duration = c.u32()?;
            Ok(timescale)
        }
        1 => {
            let _creation = c.u64()?;
            let _modification = c.u64()?;
            let timescale = c.u32()?;
            let _duration = c.u64()?;
            Ok(timescale)
        }
        other => Err(format_err(format!("unsupported AVIS mdhd version {other}"))),
    }
}

fn parse_hdlr(payload: &[u8]) -> Result<[u8; 4], DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let _pre_defined = c.u32()?;
    c.fourcc()
}

fn parse_stsd(
    payload: &[u8],
    budget: &mut MetaBudget,
) -> Result<Option<Av01SampleEntry>, DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let entry_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if entry_count > MAX_ITEMS {
        return Err(format_err("AVIS stsd entry count exceeds limit"));
    }
    for child in BoxIter::new(c.0).take(entry_count) {
        let child = child?;
        if child.box_type == *b"av01" {
            return parse_av01_sample_entry(child.payload, budget).map(Some);
        }
    }
    Ok(None)
}

fn parse_av01_sample_entry(
    payload: &[u8],
    budget: &mut MetaBudget,
) -> Result<Av01SampleEntry, DecodeError> {
    let mut c = Cursor::new(payload);
    // SampleEntry (8 bytes) + VisualSampleEntry fixed fields up to width/height (16 bytes).
    let _ = c.take(24)?;
    let width = c.u16()?;
    let height = c.u16()?;
    // Remaining fixed VisualSampleEntry fields after width/height: 50 bytes (total 78 bytes).
    let _ = c.take(50)?;

    let mut av1_config = None;
    let mut nclx = None;
    let mut icc = None;
    let mut clli = None;
    let mut mdcv = None;
    let mut clap = None;
    let mut aux_urn = None;

    for child in BoxIter::new(c.0) {
        let child = child?;
        match &child.box_type {
            b"av1C" => av1_config = Some(parse_av1c(child.payload)?),
            b"colr" => {
                if let Some(color) = parse_colr_box(child.payload, budget)? {
                    match color {
                        ColorBox::Nclx(v) => {
                            nclx.get_or_insert(v);
                        }
                        ColorBox::Icc(bytes) => {
                            icc.get_or_insert(bytes);
                        }
                    }
                }
            }
            b"clli" => clli = Some(parse_clli_box(child.payload)?),
            b"mdcv" => mdcv = Some(parse_mdcv_box(child.payload)?),
            b"pasp" => validate_pasp(child.payload)?,
            b"clap" => clap = Some(parse_clap(child.payload)?),
            b"auxC" | b"auxi" => aux_urn = Some(parse_aux_type_box(child.payload, budget)?),
            _ => {}
        }
    }

    Ok(Av01SampleEntry {
        width,
        height,
        av1_config,
        nclx,
        icc,
        clli,
        mdcv,
        clap,
        aux_urn,
    })
}

fn parse_av1c(payload: &[u8]) -> Result<Av1Config, DecodeError> {
    let mut c = Cursor::new(payload);
    let b0 = c.u8()?;
    let b1 = c.u8()?;
    let b2 = c.u8()?;
    let _b3 = c.u8()?;
    if (b0 & 0x80) == 0 || (b0 & 0x7F) != 1 {
        return Err(format_err("invalid AVIS av1C marker or version"));
    }
    let high_bitdepth = (b2 & 0x40) != 0;
    let twelve_bit = (b2 & 0x20) != 0;
    let bit_depth = if twelve_bit {
        12
    } else if high_bitdepth {
        10
    } else {
        8
    };
    Ok(Av1Config {
        seq_profile: b1 >> 5,
        bit_depth,
        monochrome: (b2 & 0x10) != 0,
    })
}

fn validate_pasp(payload: &[u8]) -> Result<(), DecodeError> {
    let mut c = Cursor::new(payload);
    let h_spacing = c.u32()?;
    let v_spacing = c.u32()?;
    if h_spacing == 0 || v_spacing == 0 {
        return Err(format_err("AVIS pasp spacing is zero"));
    }
    Ok(())
}

fn parse_clap(payload: &[u8]) -> Result<CleanAperture, DecodeError> {
    let mut c = Cursor::new(payload);
    let width_n = c.u32()?;
    let width_d = c.u32()?;
    let height_n = c.u32()?;
    let height_d = c.u32()?;
    let horiz_off_n = c.i32()?;
    let horiz_off_d = c.u32()?;
    let vert_off_n = c.i32()?;
    let vert_off_d = c.u32()?;
    if width_d == 0 || height_d == 0 || horiz_off_d == 0 || vert_off_d == 0 {
        return Err(format_err("AVIS clap denominator is zero"));
    }
    Ok(CleanAperture {
        width_n,
        width_d,
        height_n,
        height_d,
        horiz_off_n,
        horiz_off_d,
        vert_off_n,
        vert_off_d,
    })
}

fn parse_stts(payload: &[u8], budget: &mut MetaBudget) -> Result<Vec<SttsEntry>, DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let entry_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if entry_count > MAX_TABLE_ENTRIES {
        return Err(format_err("AVIS stts entry count exceeds limit"));
    }
    if entry_count
        .checked_mul(8)
        .is_none_or(|needed| needed > c.0.len())
    {
        return Err(format_err("AVIS stts entries truncated"));
    }
    let alloc_bytes = entry_count
        .checked_mul(size_of::<SttsEntry>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(alloc_bytes)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(entry_count)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: alloc_bytes,
            source,
        })?;
    let mut total_samples = 0_usize;
    for _ in 0..entry_count {
        let sample_count = c.u32()?;
        let sample_delta = c.u32()?;
        let count_usize = usize::try_from(sample_count).map_err(|_| DecodeError::SizeOverflow)?;
        total_samples = total_samples
            .checked_add(count_usize)
            .ok_or(DecodeError::SizeOverflow)?;
        if total_samples > MAX_TRACK_SAMPLES {
            return Err(format_err(
                "AVIS stts cumulative sample count exceeds limit",
            ));
        }
        entries.push(SttsEntry {
            sample_count,
            sample_delta,
        });
    }
    Ok(entries)
}

fn parse_ctts(payload: &[u8], budget: &mut MetaBudget) -> Result<Vec<CttsEntry>, DecodeError> {
    let mut c = Cursor::new(payload);
    let (version, _) = c.full_box_header()?;
    if version > 1 {
        return Err(format_err(format!(
            "unsupported AVIS ctts version {version}"
        )));
    }
    let entry_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if entry_count > MAX_TABLE_ENTRIES {
        return Err(format_err("AVIS ctts entry count exceeds limit"));
    }
    if entry_count
        .checked_mul(8)
        .is_none_or(|needed| needed > c.0.len())
    {
        return Err(format_err("AVIS ctts entries truncated"));
    }
    let alloc_bytes = entry_count
        .checked_mul(size_of::<CttsEntry>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(alloc_bytes)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(entry_count)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: alloc_bytes,
            source,
        })?;
    let mut total_samples = 0_usize;
    for _ in 0..entry_count {
        let sample_count = c.u32()?;
        let sample_offset = if version == 0 {
            i64::from(c.u32()?)
        } else {
            i64::from(c.i32()?)
        };
        let count_usize = usize::try_from(sample_count).map_err(|_| DecodeError::SizeOverflow)?;
        total_samples = total_samples
            .checked_add(count_usize)
            .ok_or(DecodeError::SizeOverflow)?;
        if total_samples > MAX_TRACK_SAMPLES {
            return Err(format_err(
                "AVIS ctts cumulative sample count exceeds limit",
            ));
        }
        entries.push(CttsEntry {
            sample_count,
            sample_offset,
        });
    }
    Ok(entries)
}

fn parse_stsc(payload: &[u8], budget: &mut MetaBudget) -> Result<Vec<StscEntry>, DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let entry_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if entry_count > MAX_TABLE_ENTRIES {
        return Err(format_err("AVIS stsc entry count exceeds limit"));
    }
    if entry_count
        .checked_mul(12)
        .is_none_or(|needed| needed > c.0.len())
    {
        return Err(format_err("AVIS stsc entries truncated"));
    }
    let alloc_bytes = entry_count
        .checked_mul(size_of::<StscEntry>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(alloc_bytes)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(entry_count)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: alloc_bytes,
            source,
        })?;
    let mut prev_first_chunk = 0_u32;
    for _ in 0..entry_count {
        let first_chunk = c.u32()?;
        let samples_per_chunk = c.u32()?;
        let _sample_desc_index = c.u32()?;
        if first_chunk == 0 || first_chunk <= prev_first_chunk {
            return Err(format_err(
                "AVIS stsc first_chunk must be strictly increasing from 1",
            ));
        }
        if samples_per_chunk == 0 {
            return Err(format_err("AVIS stsc samples_per_chunk is zero"));
        }
        prev_first_chunk = first_chunk;
        entries.push(StscEntry {
            first_chunk,
            samples_per_chunk,
        });
    }
    Ok(entries)
}

fn parse_stsz(payload: &[u8], budget: &mut MetaBudget) -> Result<SampleSizes, DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let sample_size = c.u32()?;
    let sample_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if sample_count > MAX_TRACK_SAMPLES {
        return Err(format_err("AVIS stsz sample count exceeds limit"));
    }
    if sample_size != 0 {
        return Ok(SampleSizes::Constant {
            size: sample_size,
            count: sample_count,
        });
    }
    if sample_count
        .checked_mul(4)
        .is_none_or(|needed| needed > c.0.len())
    {
        return Err(format_err("AVIS stsz sample sizes truncated"));
    }
    let alloc_bytes = sample_count
        .checked_mul(size_of::<u32>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(alloc_bytes)?;
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(sample_count)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: alloc_bytes,
            source,
        })?;
    for _ in 0..sample_count {
        sizes.push(c.u32()?);
    }
    Ok(SampleSizes::Variable(sizes))
}

fn parse_stz2(payload: &[u8], budget: &mut MetaBudget) -> Result<SampleSizes, DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let _reserved = c.take(3)?;
    let field_size = c.u8()?;
    let sample_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if sample_count > MAX_TRACK_SAMPLES {
        return Err(format_err("AVIS stz2 sample count exceeds limit"));
    }
    let needed_bytes = match field_size {
        4 => sample_count.div_ceil(2),
        8 => sample_count,
        16 => sample_count
            .checked_mul(2)
            .ok_or(DecodeError::SizeOverflow)?,
        other => {
            return Err(format_err(format!(
                "unsupported AVIS stz2 field_size {other}"
            )));
        }
    };
    if needed_bytes > c.0.len() {
        return Err(format_err("AVIS stz2 sample sizes truncated"));
    }
    let alloc_bytes = sample_count
        .checked_mul(size_of::<u32>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(alloc_bytes)?;
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(sample_count)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: alloc_bytes,
            source,
        })?;
    match field_size {
        4 => {
            let mut remaining = sample_count;
            while remaining > 0 {
                let byte = c.u8()?;
                sizes.push(u32::from(byte >> 4));
                remaining -= 1;
                if remaining > 0 {
                    sizes.push(u32::from(byte & 0x0F));
                    remaining -= 1;
                }
            }
        }
        8 => {
            for _ in 0..sample_count {
                sizes.push(u32::from(c.u8()?));
            }
        }
        16 => {
            for _ in 0..sample_count {
                sizes.push(u32::from(c.u16()?));
            }
        }
        _ => unreachable!(),
    }
    Ok(SampleSizes::Variable(sizes))
}

fn parse_stco(
    payload: &[u8],
    is_co64: bool,
    budget: &mut MetaBudget,
) -> Result<Vec<u64>, DecodeError> {
    let mut c = Cursor::new(payload);
    let _ = c.full_box_header()?;
    let entry_count = usize::try_from(c.u32()?).map_err(|_| DecodeError::SizeOverflow)?;
    if entry_count > MAX_TABLE_ENTRIES {
        return Err(format_err("AVIS chunk offset count exceeds limit"));
    }
    let wire_bytes = if is_co64 { 8_usize } else { 4_usize };
    if entry_count
        .checked_mul(wire_bytes)
        .is_none_or(|needed| needed > c.0.len())
    {
        return Err(format_err("AVIS chunk offset table truncated"));
    }
    let alloc_bytes = entry_count
        .checked_mul(size_of::<u64>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(alloc_bytes)?;
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(entry_count)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: alloc_bytes,
            source,
        })?;
    for _ in 0..entry_count {
        let offset = if is_co64 {
            c.u64()?
        } else {
            u64::from(c.u32()?)
        };
        offsets.push(offset);
    }
    Ok(offsets)
}

fn build_track_samples(
    sizes: &SampleSizes,
    stts: &[SttsEntry],
    ctts: Option<&[CttsEntry]>,
    stsc: &[StscEntry],
    chunk_offsets: &[u64],
    file_len: usize,
    budget: &mut MetaBudget,
) -> Result<Vec<TrackSample>, DecodeError> {
    let sample_count = sizes.len();
    if sample_count == 0 {
        return Ok(Vec::new());
    }
    if stsc.is_empty() || chunk_offsets.is_empty() {
        return Err(format_err(
            "AVIS track has samples but empty stsc or chunk offsets",
        ));
    }
    if stsc[0].first_chunk != 1 {
        return Err(format_err("AVIS stsc must start at chunk 1"));
    }

    let alloc_bytes = sample_count
        .checked_mul(size_of::<TrackSample>())
        .ok_or(DecodeError::SizeOverflow)?;
    budget.charge(alloc_bytes)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(sample_count)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: alloc_bytes,
            source,
        })?;

    let file_len_u64 = u64::try_from(file_len).unwrap_or(u64::MAX);
    let total_chunks = chunk_offsets.len();
    let mut sample_idx = 0_usize;

    for (run_idx, run) in stsc.iter().enumerate() {
        if sample_idx >= sample_count {
            break;
        }
        let start_chunk_1 =
            usize::try_from(run.first_chunk).map_err(|_| DecodeError::SizeOverflow)?;
        if start_chunk_1 > total_chunks {
            return Err(format_err(
                "AVIS stsc first_chunk exceeds chunk offset count",
            ));
        }
        let end_chunk_1 = match stsc.get(run_idx + 1) {
            Some(next) => {
                let next_1 =
                    usize::try_from(next.first_chunk).map_err(|_| DecodeError::SizeOverflow)?;
                next_1.min(total_chunks + 1)
            }
            None => total_chunks + 1,
        };
        for &chunk_offset in &chunk_offsets[(start_chunk_1 - 1)..(end_chunk_1 - 1)] {
            let mut cursor_offset = chunk_offset;
            for _ in 0..run.samples_per_chunk {
                if sample_idx >= sample_count {
                    break;
                }
                let size_u32 = sizes.get(sample_idx);
                let end_u64 = cursor_offset
                    .checked_add(u64::from(size_u32))
                    .ok_or(DecodeError::SizeOverflow)?;
                if end_u64 > file_len_u64 {
                    return Err(format_err(
                        "AVIS sample offset/size extends past end of file",
                    ));
                }
                let offset =
                    usize::try_from(cursor_offset).map_err(|_| DecodeError::SizeOverflow)?;
                let size = usize::try_from(size_u32).map_err(|_| DecodeError::SizeOverflow)?;
                samples.push(TrackSample {
                    offset,
                    size,
                    dts: 0,
                    pts: 0,
                    duration: 0,
                });
                cursor_offset = end_u64;
                sample_idx += 1;
            }
            if sample_idx >= sample_count {
                break;
            }
        }
    }

    if samples.len() != sample_count {
        return Err(format_err(
            "AVIS stsc/stco chunk table does not cover all declared samples",
        ));
    }

    apply_sample_timing(&mut samples, stts, ctts, budget)?;
    Ok(samples)
}

fn apply_sample_timing(
    samples: &mut [TrackSample],
    stts: &[SttsEntry],
    ctts: Option<&[CttsEntry]>,
    budget: &mut MetaBudget,
) -> Result<(), DecodeError> {
    let sample_count = samples.len();
    let mut dts = 0_i64;
    let mut stts_pos = 0_usize;
    for entry in stts {
        for _ in 0..entry.sample_count {
            if stts_pos >= sample_count {
                return Err(format_err(
                    "AVIS stts sample count exceeds stsz sample count",
                ));
            }
            samples[stts_pos].dts = dts;
            samples[stts_pos].pts = dts;
            samples[stts_pos].duration = u64::from(entry.sample_delta);
            dts = dts
                .checked_add(i64::from(entry.sample_delta))
                .ok_or(DecodeError::SizeOverflow)?;
            stts_pos += 1;
        }
    }
    if stts_pos != sample_count {
        return Err(format_err(
            "AVIS stts sample count is smaller than stsz sample count",
        ));
    }

    if let Some(ctts_entries) = ctts {
        let mut ctts_pos = 0_usize;
        for entry in ctts_entries {
            for _ in 0..entry.sample_count {
                if ctts_pos >= sample_count {
                    return Err(format_err(
                        "AVIS ctts sample count exceeds stsz sample count",
                    ));
                }
                samples[ctts_pos].pts = samples[ctts_pos]
                    .dts
                    .checked_add(entry.sample_offset)
                    .ok_or(DecodeError::SizeOverflow)?;
                ctts_pos += 1;
            }
        }
        if ctts_pos != sample_count {
            return Err(format_err(
                "AVIS ctts sample count is smaller than stsz sample count",
            ));
        }

        let needs_reorder = samples.windows(2).any(|w| w[0].pts > w[1].pts);
        if needs_reorder {
            let order_bytes = sample_count
                .checked_mul(size_of::<usize>())
                .ok_or(DecodeError::SizeOverflow)?;
            budget.charge(order_bytes)?;
            let mut order = Vec::new();
            order.try_reserve_exact(sample_count).map_err(|source| {
                DecodeError::ScratchAllocation {
                    required: order_bytes,
                    source,
                }
            })?;
            order.extend(0..sample_count);
            order.sort_by_key(|&idx| (samples[idx].pts, idx));
            for pos in 0..order.len().saturating_sub(1) {
                let cur = order[pos];
                let next = order[pos + 1];
                if let Some(gap) = samples[next].pts.checked_sub(samples[cur].pts)
                    && let Ok(gap_u64) = u64::try_from(gap)
                    && gap_u64 > 0
                {
                    samples[cur].duration = gap_u64;
                }
            }
        } else {
            for cur in 0..sample_count.saturating_sub(1) {
                if let Some(gap) = samples[cur + 1].pts.checked_sub(samples[cur].pts)
                    && let Ok(gap_u64) = u64::try_from(gap)
                    && gap_u64 > 0
                {
                    samples[cur].duration = gap_u64;
                }
            }
        }
    }

    Ok(())
}

#[test]
fn replaced_container_tables_are_not_counted() {
    let mut location = vec![0, 0, 0, 0, 0x44, 0, 0, 1, 0, 7, 0, 0, 0, 200];
    location.resize(location.len() + 200 * 8, 0);
    let mut entry = b"\x02\0\0\0\0\x07\0\0mime\0application/rdf+xml\0".to_vec();
    let length = u32::try_from(entry.len() + 8).expect("length");
    entry.splice(0..0, [&length.to_be_bytes()[..], b"infe"].concat());
    let info = [&[0, 0, 0, 0, 0, 1][..], &entry].concat();

    let mut budget = MetaBudget::new(1 << 20);
    let (mut items, mut locations) = (HashMap::new(), HashMap::new());
    let mut used = Vec::new();
    for _ in 0..3 {
        parse_iinf(&info, &mut items, &mut budget).expect("iinf");
        parse_iloc(&location, &mut locations, &mut budget).expect("iloc");
        used.push(budget.used);
    }
    let text = "application/rdf+xml".len();
    let tables = map_bytes(&items) + map_bytes(&locations);
    let held = tables + text + 200 * size_of::<ItemExtent>();
    assert_eq!(used, [held; 3]);
}

/// A map with no empty place grows for a new entry, but not for one that it has.
#[test]
fn a_full_container_table_does_not_grow_for_a_known_item() {
    const ITEMS: u16 = 28_672;
    let locations_of = |ids: &[u16]| {
        let count = u16::try_from(ids.len()).expect("items");
        let mut payload = vec![0, 0, 0, 0, 0, 0];
        payload.extend(count.to_be_bytes());
        for id in ids {
            payload.extend([id.to_be_bytes(), [0; 2], [0; 2]].as_flattened());
        }
        payload
    };
    let info_of = |id: u16| {
        let mut entry = vec![2, 0, 0, 0];
        entry.extend(id.to_be_bytes());
        entry.extend(b"\0\0av01\0");
        let length = u32::try_from(entry.len() + 8).expect("length");
        [&length.to_be_bytes()[..], b"infe", &entry].concat()
    };
    let ids: Vec<_> = (0..ITEMS).collect();
    let infos: Vec<_> = ids.iter().flat_map(|&id| info_of(id)).collect();
    let mut budget = MetaBudget::new(1 << 30);
    let (mut items, mut locations) = (HashMap::new(), HashMap::new());
    parse_iloc(&locations_of(&ids), &mut locations, &mut budget).expect("iloc");
    parse_iinf(&[&[0; 6][..], &infos].concat(), &mut items, &mut budget).expect("iinf");
    let full = usize::from(ITEMS);
    assert_eq!([locations.capacity(), items.capacity()], [full; 2]);
    parse_iloc(&locations_of(&[7]), &mut locations, &mut budget).expect("iloc");
    parse_iinf(
        &[&[0; 6][..], &info_of(7)].concat(),
        &mut items,
        &mut budget,
    )
    .expect("iinf");
    assert_eq!([locations.capacity(), items.capacity()], [full; 2]);
    assert_eq!(budget.used, map_bytes(&items) + map_bytes(&locations));
}
