//! Reads single values from a block of EXIF, which is a TIFF file without pixels.

use exif::{Context, Tag};

use crate::units::usize_from_u32;

/// Images in a row, such as the photo and its thumbnail.
const MAX_IMAGE_DIRECTORIES: usize = 8;
/// Each of these images can have an EXIF, a GPS and an interoperability directory.
const MAX_DIRECTORIES: usize = MAX_IMAGE_DIRECTORIES * 4;
/// The number of errors that [`ExifBlock::errors`] describes. It counts the others.
const MAX_LISTED_ERRORS: usize = 3;

const BYTE: u16 = 1;
const ASCII: u16 = 2;
const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const UNDEFINED: u16 = 7;
const SIGNED_RATIONAL: u16 = 10;

/// The requested values of the first image in a block.
///
/// INVARIANT: directories and values can overlap, so a small block can list any number of
/// them. `kamadak-exif` keeps them all, which took hundreds of megabytes. So this only
/// refers to the block and copies nothing from it (`crafted_exif_takes_no_memory`), and it
/// opens at most [`MAX_DIRECTORIES`], which bounds the time
/// (`only_so_many_exif_directories_are_read`). Otherwise it finds the same values and
/// errors as the crate (`exif_is_read_like_kamadak_exif_reads_it`).
pub(crate) struct ExifBlock<'a> {
    data: &'a [u8],
    is_little_endian: bool,
    values: Vec<(Tag, Option<ExifValue<'a>>)>,
    /// Where the directories start that were read.
    directories: Vec<usize>,
    listed_errors: Vec<&'static str>,
    error_count: usize,
}

impl<'a> ExifBlock<'a> {
    /// Looks for the values of `tags`. Broken entries and directories are skipped, and the
    /// last entry of a tag counts. Fails only if the header is invalid.
    pub(crate) fn read(data: &'a [u8], tags: &[Tag]) -> Result<Self, &'static str> {
        if data.len() < 8 {
            return Err("Truncated TIFF header");
        }
        let is_little_endian = match &data[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err("Invalid TIFF byte order"),
        };
        let mut block = Self {
            data,
            is_little_endian,
            values: tags.iter().map(|&tag| (tag, None)).collect(),
            directories: Vec::new(),
            listed_errors: Vec::new(),
            error_count: 0,
        };
        if block.u16_at(2) != Some(42) {
            return Err("Invalid forty two");
        }
        if let Err(error) = block.read_images() {
            block.add_error(error);
        }
        Ok(block)
    }

    /// The value of one of the tags that were passed to [`Self::read`].
    pub(crate) fn value(&self, tag: Tag) -> Option<ExifValue<'a>> {
        let found = self.values.iter().find(|(other, _)| *other == tag);
        debug_assert!(found.is_some(), "{tag} was not requested");
        found?.1
    }

    /// Describes what was skipped.
    pub(crate) fn errors(&self) -> Option<String> {
        if self.error_count == 0 {
            return None;
        }
        let listed = self.listed_errors.join(", ");
        let others = self.error_count - self.listed_errors.len();
        Some(if others == 0 {
            format!("partially parsed EXIF: {listed}")
        } else {
            format!("partially parsed EXIF: {listed}, and {others} more")
        })
    }

    fn add_error(&mut self, error: &'static str) {
        self.error_count += 1;
        if self.listed_errors.len() < MAX_LISTED_ERRORS {
            self.listed_errors.push(error);
        }
    }

    fn read_images(&mut self) -> Result<(), &'static str> {
        let mut start = self.u32_at(4).ok_or("Truncated TIFF header")?;
        let mut index = 0;
        while start != 0 {
            if index == MAX_IMAGE_DIRECTORIES {
                return Err("Limit the IFD count to 8");
            }
            start = self.read_directory(start, Context::Tiff, index == 0)?;
            index += 1;
        }
        Ok(())
    }

    /// Reads a directory and those that it points to. Returns the offset of the next one,
    /// or 0.
    fn read_directory(
        &mut self,
        start: u32,
        context: Context,
        is_first_image: bool,
    ) -> Result<u32, &'static str> {
        let start = usize_from_u32(start);
        let count = self.u16_at(start).ok_or("Truncated IFD count")?;
        if self.directories.contains(&start) {
            return Err("Already visited IFD detected");
        }
        if self.directories.len() == MAX_DIRECTORIES {
            return Err("Too many IFDs");
        }
        self.directories.push(start);

        let mut offset = start + 2;
        for _ in 0..count {
            let entry = self.chunk_at(offset).ok_or("Truncated IFD")?;
            offset += entry.len();
            if let Err(error) = self.read_entry(entry, context, is_first_image) {
                self.add_error(error);
            }
        }
        self.u32_at(offset).ok_or("Truncated next IFD offset")
    }

    fn read_entry(
        &mut self,
        entry: &'a [u8; 12],
        context: Context,
        is_first_image: bool,
    ) -> Result<(), &'static str> {
        let is_little_endian = self.is_little_endian;
        let [t0, t1, k0, k1, c0, c1, c2, c3, inline @ ..] = entry;
        let tag = Tag(context, u16_from([*t0, *t1], is_little_endian));
        let kind = u16_from([*k0, *k1], is_little_endian);
        let count = u32_from([*c0, *c1, *c2, *c3], is_little_endian);
        let length = unit_bytes(kind)
            .checked_mul(usize_from_u32(count))
            .ok_or("Invalid entry count")?;
        // A small value takes the place of its offset.
        let bytes = inline.get(..length).or_else(|| {
            let start = usize_from_u32(u32_from(*inline, is_little_endian));
            self.data.get(start..)?.get(..length)
        });
        let value = ExifValue {
            kind,
            bytes: bytes.ok_or("Truncated field value")?,
            is_little_endian,
        };

        // INVARIANT: no directory can point to one of its own kind, so this ends.
        let context = match tag {
            Tag::ExifIFDPointer => Context::Exif,
            Tag::GPSInfoIFDPointer => Context::Gps,
            Tag::InteropIFDPointer => Context::Interop,
            _ => {
                let mut wanted = self.values.iter_mut().filter(|_| is_first_image);
                if let Some((_, found)) = wanted.find(|(other, _)| *other == tag) {
                    *found = Some(value);
                }
                return Ok(());
            }
        };
        let start = value.unsigned().ok_or("Invalid pointer")?;
        match self.read_directory(start, context, is_first_image)? {
            0 => Ok(()),
            _ => Err("Unexpected next IFD"),
        }
    }

    fn chunk_at<const N: usize>(&self, offset: usize) -> Option<&'a [u8; N]> {
        self.data.get(offset..)?.first_chunk()
    }

    fn u16_at(&self, offset: usize) -> Option<u16> {
        let bytes = self.chunk_at(offset)?;
        Some(u16_from(*bytes, self.is_little_endian))
    }

    fn u32_at(&self, offset: usize) -> Option<u32> {
        let bytes = self.chunk_at(offset)?;
        Some(u32_from(*bytes, self.is_little_endian))
    }
}

/// A value that is still in its block. One of another type than asked for is `None`.
#[derive(Clone, Copy)]
pub(crate) struct ExifValue<'a> {
    kind: u16,
    /// Empty if the type is unknown.
    bytes: &'a [u8],
    is_little_endian: bool,
}

impl<'a> ExifValue<'a> {
    /// Texts, each with a zero byte at its end.
    pub(crate) fn text(self) -> Option<&'a [u8]> {
        (self.kind == ASCII).then_some(self.bytes)
    }

    /// Bytes without a meaning that the block tells.
    #[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
    pub(crate) fn opaque(self) -> Option<&'a [u8]> {
        [BYTE, UNDEFINED].contains(&self.kind).then_some(self.bytes)
    }

    /// The first of the unsigned integers.
    pub(crate) fn unsigned(self) -> Option<u32> {
        match self.kind {
            BYTE => self.bytes.first().map(|&byte| byte.into()),
            SHORT => {
                let bytes = self.bytes.first_chunk()?;
                Some(u16_from(*bytes, self.is_little_endian).into())
            }
            LONG => {
                let bytes = self.bytes.first_chunk()?;
                Some(u32_from(*bytes, self.is_little_endian))
            }
            _ => None,
        }
    }

    /// The numerators and denominators of the unsigned fractions.
    pub(crate) fn rationals(self) -> Option<impl Iterator<Item = (u32, u32)>> {
        (self.kind == RATIONAL).then(|| self.pairs())
    }

    /// The numerators and denominators of the signed fractions.
    pub(crate) fn signed_rationals(self) -> Option<impl Iterator<Item = (i32, i32)>> {
        let signed = |(numerator, denominator): (u32, u32)| {
            (numerator.cast_signed(), denominator.cast_signed())
        };
        (self.kind == SIGNED_RATIONAL).then(|| self.pairs().map(signed))
    }

    fn pairs(self) -> impl Iterator<Item = (u32, u32)> {
        let (numbers, _) = self.bytes.as_chunks::<4>();
        let (pairs, _) = numbers.as_chunks::<2>();
        let number = move |bytes| u32_from(bytes, self.is_little_endian);
        pairs.iter().map(move |&[a, b]| (number(a), number(b)))
    }
}

/// The size of one number or character. 0 if the type is unknown.
const fn unit_bytes(kind: u16) -> usize {
    match kind {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 => 4,
        5 | 10 | 12 => 8,
        _ => 0,
    }
}

const fn u16_from(bytes: [u8; 2], is_little_endian: bool) -> u16 {
    if is_little_endian {
        u16::from_le_bytes(bytes)
    } else {
        u16::from_be_bytes(bytes)
    }
}

const fn u32_from(bytes: [u8; 4], is_little_endian: bool) -> u32 {
    if is_little_endian {
        u32::from_le_bytes(bytes)
    } else {
        u32::from_be_bytes(bytes)
    }
}

#[cfg(test)]
mod tests;
