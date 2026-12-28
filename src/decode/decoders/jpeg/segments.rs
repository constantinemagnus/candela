//! The metadata in a JPEG, which is read from the file and kept from `zune-jpeg`.

use std::cell::RefCell;

use zune_core::bytestream::{ZByteIoError, ZByteReaderTrait, ZCursor, ZSeekFrom};

use crate::decode::DecodeError;

const APP1: u8 = 0xE1;
const APP2: u8 = 0xE2;
const APP13: u8 = 0xED;
const EXIF: &[u8] = b"Exif\0\0";
const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const EXTENDED_XMP: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";
/// The identifier, the size and the offset of a part of extended XMP.
const EXTENDED_XMP_HEADER_BYTES: usize = 40;
const ICC_PROFILE: &[u8] = b"ICC_PROFILE\0";
const ISO_GAIN_MAP: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const MPF: &[u8] = b"MPF\0";
const IPTC: &[u8] = b"Photoshop 3.0\0";

/// The most parts that a profile can have.
const MAX_ICC_CHUNKS: usize = 255;
/// `zune-jpeg` reads no more pixel data than this at once.
const LONGEST_PIXEL_READ: usize = 6;

/// The metadata in the header of a JPEG, all of it still in the file.
#[derive(Default)]
pub(super) struct Segments<'a> {
    pub(super) exif: Option<&'a [u8]>,
    pub(super) xmp: Option<&'a [u8]>,
    /// ISO 21496-1 metadata, empty if it holds nothing but a version.
    pub(super) iso_gain_map: Option<&'a [u8]>,
    /// The list of further images, and where it starts in the file.
    pub(super) images: Option<(u64, &'a [u8])>,
    /// No more than one above [`MAX_ICC_CHUNKS`].
    icc: Vec<IccChunk<'a>>,
}

struct IccChunk<'a> {
    number: u8,
    count: u8,
    data: &'a [u8],
}

/// The parts of a color profile in their order.
pub(super) struct IccProfile<'a>(Vec<&'a [u8]>);

impl IccProfile<'_> {
    pub(super) fn len(&self) -> usize {
        self.0.iter().map(|chunk| chunk.len()).sum()
    }

    /// The whole profile in memory of just its size.
    pub(super) fn copy(&self) -> Result<Vec<u8>, DecodeError> {
        let required = self.len();
        let mut profile = Vec::new();
        profile
            .try_reserve_exact(required)
            .map_err(|source| DecodeError::ScratchAllocation { required, source })?;
        for chunk in &self.0 {
            profile.extend_from_slice(chunk);
        }
        Ok(profile)
    }
}

impl<'a> Segments<'a> {
    /// `None` without a profile, and if the numbers of its parts are not 1 to their count.
    pub(super) fn icc_profile(&self) -> Option<IccProfile<'a>> {
        let mut chunks: Vec<_> = self.icc.iter().collect();
        chunks.sort_unstable_by_key(|chunk| chunk.number);
        let is_whole = (1..=chunks.len())
            .zip(&chunks)
            .all(|(number, chunk)| usize::from(chunk.number) == number)
            && chunks
                .iter()
                .all(|chunk| usize::from(chunk.count) == chunks.len());
        (is_whole && !chunks.is_empty())
            .then(|| IccProfile(chunks.into_iter().map(|chunk| chunk.data).collect()))
    }

    /// Notes what a segment holds. Returns whether `zune-jpeg` would keep a copy of it.
    ///
    /// INVARIANT: takes the same segments as `zune-jpeg` 0.5.17 does, and of several the
    /// same one (`jpeg_metadata_is_what_zune_jpeg_finds`).
    fn add(&mut self, marker: u8, start: usize, body: &'a [u8]) -> bool {
        let after = |signature| body.strip_prefix(signature).filter(|data| !data.is_empty());
        match marker {
            APP1 => {
                if let Some(exif) = after(EXIF) {
                    self.exif = Some(exif);
                } else if let Some(xmp) = after(XMP) {
                    self.xmp = Some(xmp);
                } else {
                    // A shorter one is an error of the image.
                    return after(EXTENDED_XMP)
                        .is_some_and(|data| data.len() >= EXTENDED_XMP_HEADER_BYTES);
                }
            }
            APP2 => {
                if let Some([number, count, data @ ..]) = after(ICC_PROFILE)
                    && !data.is_empty()
                {
                    // More of them are no profile, however many there are.
                    if self.icc.len() <= MAX_ICC_CHUNKS {
                        self.icc.push(IccChunk {
                            number: *number,
                            count: *count,
                            data,
                        });
                    }
                } else if let Some(data) = after(ISO_GAIN_MAP).filter(|data| data.len() >= 4) {
                    let data = if data.len() == 4 { &[] } else { data };
                    self.iso_gain_map.get_or_insert(data);
                } else if let Some(images) = after(MPF) {
                    self.images = Some(((start + MPF.len()) as u64, images));
                } else {
                    return false;
                }
            }
            APP13 => return after(IPTC).is_some(),
            _ => return false,
        }
        true
    }
}

/// Reads a JPEG for `zune-jpeg` and hides its metadata.
///
/// INVARIANT: `zune-jpeg` would copy each segment that it knows, any number of them and also
/// behind the header, and join the parts of profiles and of extended XMP in more copies. All
/// that nobody counts. So it gets such a segment with another first byte, which it skips
/// like an unknown one, and only its buffer for one segment is left, of up to 64 KiB
/// (`jpeg_metadata_that_nothing_uses_takes_no_memory`).
pub(super) struct SegmentReader<'a, 's> {
    file: &'a [u8],
    cursor: ZCursor<&'a [u8]>,
    /// Where the last segment ends. It is read in several parts.
    segment_end: usize,
    segments: &'s RefCell<Segments<'a>>,
}

impl<'a, 's> SegmentReader<'a, 's> {
    pub(super) fn new(file: &'a [u8], segments: &'s RefCell<Segments<'a>>) -> Self {
        Self {
            file,
            cursor: ZCursor::new(file),
            segment_end: 0,
            segments,
        }
    }

    /// Looks for metadata in what was just read.
    ///
    /// INVARIANT: only the body of a segment is read in parts longer than
    /// [`LONGEST_PIXEL_READ`]. Anything shorter can be pixels, so it is never changed, and it
    /// says nothing about where a segment ends (`jpeg_pixels_never_hide_a_segment`).
    #[cold]
    fn inspect(&mut self, buffer: &mut [u8]) -> Result<(), ZByteIoError> {
        let end = usize::try_from(self.cursor.z_position()?)?;
        let start = end - buffer.len();
        if start < self.segment_end {
            return Ok(());
        }
        let (before, rest) = self.file.split_at(start);
        // The length counts itself.
        let Some(&[marker, high, low]) = before.last_chunk() else {
            return Ok(());
        };
        let length = usize::from(u16::from_be_bytes([high, low])).saturating_sub(2);
        let Some(body) = rest.get(..length) else {
            return Ok(()); // Cut off, which is an error.
        };
        if buffer.len() > LONGEST_PIXEL_READ {
            self.segment_end = start + length;
            if self.segments.borrow_mut().add(marker, start, body) {
                buffer[0] = 0;
            }
        } else if length == buffer.len() {
            // A list of images can be as short, but then its copy is, too.
            self.segments.borrow_mut().add(marker, start, body);
        }
        Ok(())
    }
}

impl ZByteReaderTrait for SegmentReader<'_, '_> {
    #[inline]
    fn read_byte_no_error(&mut self) -> u8 {
        self.cursor.read_byte_no_error()
    }

    #[inline]
    fn read_exact_bytes(&mut self, buffer: &mut [u8]) -> Result<(), ZByteIoError> {
        self.cursor.read_exact_bytes(buffer)?;
        if buffer.len() > LONGEST_PIXEL_READ
            || (buffer.len() > MPF.len() && buffer.starts_with(MPF))
        {
            self.inspect(buffer)?;
        }
        Ok(())
    }

    #[inline]
    fn read_bytes(&mut self, buffer: &mut [u8]) -> Result<usize, ZByteIoError> {
        self.cursor.read_bytes(buffer)
    }

    #[inline]
    fn peek_bytes(&mut self, buffer: &mut [u8]) -> Result<usize, ZByteIoError> {
        self.cursor.peek_bytes(buffer)
    }

    #[inline]
    fn peek_exact_bytes(&mut self, buffer: &mut [u8]) -> Result<(), ZByteIoError> {
        self.cursor.peek_exact_bytes(buffer)
    }

    #[inline]
    fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
        self.cursor.z_seek(from)
    }

    #[inline]
    fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
        self.cursor.is_eof()
    }

    #[inline]
    fn z_position(&mut self) -> Result<u64, ZByteIoError> {
        self.cursor.z_position()
    }

    #[inline]
    fn read_remaining(&mut self, sink: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
        self.cursor.read_remaining(sink)
    }
}

#[cfg(test)]
mod tests {
    use zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;

    use super::*;

    type Segment = (u8, Vec<u8>);

    fn segment((marker, body): &Segment) -> Vec<u8> {
        let length = u16::try_from(body.len() + 2).expect("a segment");
        [&[0xFF, *marker], &length.to_be_bytes()[..], body].concat()
    }

    /// One gray block, whose only code is one bit long, with `header` in front of it.
    fn jpeg(header: &[u8], behind: &[u8]) -> Vec<u8> {
        jpeg_with_pixels(header, &[0b0011_1111], behind)
    }

    fn jpeg_with_pixels(header: &[u8], pixels: &[u8], behind: &[u8]) -> Vec<u8> {
        let codes = |table: u8| segment(&(0xC4, [&[table, 1][..], &[0; 16]].concat()));
        [
            &[0xFF, 0xD8],
            header,
            &segment(&(0xDB, [&[0][..], &[1; 64]].concat())),
            &segment(&(0xC0, vec![8, 0, 8, 0, 8, 1, 1, 0x11, 0])),
            &codes(0),
            &codes(0x10),
            &segment(&(0xDA, vec![1, 1, 0, 0, 63, 0])),
            pixels,
            behind,
            &[0xFF, 0xD9],
        ]
        .concat()
    }

    fn assert_same_metadata(name: &str, file: &[u8]) {
        let options = DecoderOptions::default();
        let mut expected = JpegDecoder::new_with_options(ZCursor::new(file), options);
        let segments = RefCell::default();
        let reader = SegmentReader::new(file, &segments);
        let mut actual = JpegDecoder::new_with_options(reader, options);
        let results = [expected.decode_headers(), actual.decode_headers()];
        let [expected_error, actual_error] =
            results.map(|result| result.err().map(|error| format!("{error:?}")));
        assert_eq!(actual_error, expected_error, "{name}");
        if expected_error.is_some() {
            return;
        }
        let found = segments.take();
        let info = expected.info().expect("headers");
        assert_eq!(found.exif, info.exif_data.as_deref(), "{name}");
        assert_eq!(found.xmp, info.xmp_data.as_deref(), "{name}");
        let gain_map = info.gain_map_info.first().map(|info| &info.data[..]);
        assert_eq!(found.iso_gain_map, gain_map, "{name}");
        let images = info
            .multi_picture_information_offset
            .zip(info.multi_picture_information.as_deref());
        assert_eq!(found.images, images, "{name}");
        let profile = found.icc_profile();
        assert_eq!(
            profile.as_ref().map(IccProfile::len),
            expected.icc_profile().map(|profile| profile.len()),
            "{name}"
        );
        let profile = profile.map(|profile| profile.copy().expect("memory"));
        assert_eq!(profile, expected.icc_profile(), "{name}");

        // `zune-jpeg` got none of it, except for lists of up to two bytes.
        let info = actual.info().expect("headers");
        assert!(info.exif_data.is_none() && info.xmp_data.is_none() && info.iptc_data.is_none());
        assert!(info.extended_xmp.is_none() && info.gain_map_info.is_empty());
        let images = info.multi_picture_information.map_or(0, |list| list.len());
        assert!(images <= 2, "{name}: {images} bytes");
        assert!(actual.icc_profile().is_none(), "{name}");

        let results = [expected.decode(), actual.decode()];
        let [expected, pixels] = results.map(|pixels| pixels.map_err(|error| format!("{error:?}")));
        assert_eq!(pixels, expected, "{name}");
        // Nor what comes behind the header.
        assert!(actual.icc_profile().is_none(), "{name}");
        assert!(actual.exif().is_none(), "{name}");
    }

    fn icc_chunk(number: u8, count: u8, data: &[u8]) -> Segment {
        (0xE2, [ICC_PROFILE, &[number, count], data].concat())
    }

    fn metadata() -> Vec<Segment> {
        let mut extended = [EXTENDED_XMP, &[b'0'; 32]].concat();
        extended.extend([4_u32, 0].map(u32::to_be_bytes).as_flattened());
        extended.extend(b"text");
        vec![
            (0xE1, [EXIF, b"exif"].concat()),
            (0xE1, [XMP, b"<a/>"].concat()),
            (0xE1, extended),
            (0xE2, [ISO_GAIN_MAP, &[0; 4]].concat()),
            (0xE2, [ISO_GAIN_MAP, &[1; 70]].concat()),
            (0xE2, [MPF, b"II\x2a\0 list"].concat()),
            icc_chunk(1, 1, b"profile"),
            (0xED, [IPTC, b"iptc"].concat()),
        ]
    }

    #[test]
    fn jpeg_metadata_is_what_zune_jpeg_finds() {
        let all = metadata();
        let join = |segments: &[Segment]| segments.iter().flat_map(segment).collect::<Vec<_>>();
        assert_same_metadata("all", &jpeg(&join(&all), &join(&all)));
        assert_same_metadata("none", &jpeg(&[], &[]));
        for (index, (marker, body)) in all.iter().enumerate() {
            // Cut at any place, twice, before and behind whole ones, and with other markers.
            for length in 0..=body.len() {
                let cut = (*marker, body[..length].to_vec());
                let name = format!("segment {index}, {length} bytes");
                let whole = (*marker, body.clone());
                for segments in [
                    vec![cut.clone()],
                    vec![cut.clone(), whole.clone()],
                    vec![whole, cut],
                ] {
                    let segments = join(&segments);
                    assert_same_metadata(&name, &jpeg(&segments, &[]));
                    assert_same_metadata(&name, &jpeg(&[], &segments));
                }
            }
            for marker in [0xE0, 0xE1, 0xE2, 0xE3, 0xED, 0xFE] {
                let other = segment(&(marker, body.clone()));
                assert_same_metadata(
                    &format!("segment {index} as {marker:x}"),
                    &jpeg(&other, &[]),
                );
            }
            // What comes between a marker and the one before it.
            let whole = segment(&(*marker, body.clone()));
            for between in [
                &[0xFF][..],
                &[0xFF, 0xFF],
                &[1, 2, 3, 4, 5],
                &[0],
                &[0xFF, 0],
            ] {
                let name = format!("segment {index} behind {between:x?}");
                assert_same_metadata(&name, &jpeg(&[between, &whole].concat(), &[]));
            }
            let zeros = [&[0xFF, 0, 0], &whole[1..]].concat();
            assert_same_metadata(&format!("segment {index} behind zeros"), &jpeg(&zeros, &[]));
        }
    }

    /// Pixels can look like a list of images, behind what looks like a length.
    #[test]
    fn jpeg_pixels_never_hide_a_segment() {
        let mut all: Vec<_> = metadata().iter().flat_map(segment).collect();
        // The header ends with 0x3F00, which would be the length.
        all.extend(segment(&(0xFE, vec![0; 0x4000])));
        for padding in 0..8 {
            for end in [&b""[..], &[0], b"MPF\0MPF\0"] {
                let pixels = [&vec![0; padding][..], b"MPF\0\x01\x02\x03", end].concat();
                let name = format!("{padding} bytes before the list, {end:?} behind it");
                assert_same_metadata(&name, &jpeg_with_pixels(&[], &pixels, &all));
                assert_same_metadata(&name, &jpeg_with_pixels(&all, &pixels, &all));
            }
        }
    }

    #[test]
    fn jpeg_profiles_are_joined_like_zune_jpeg_joins_them() {
        let numbers = [
            &[][..],
            &[(1, 1)],
            &[(0, 1)],
            &[(1, 0)],
            &[(1, 2)],
            &[(2, 2), (1, 2)],
            &[(1, 2), (1, 2)],
            &[(1, 2), (2, 3)],
            &[(0, 2), (1, 2)],
            &[(3, 3), (1, 3), (2, 3)],
            &[(1, 3), (2, 3)],
            &[(1, 3), (2, 3), (4, 3)],
            &[(1, 1), (1, 1)],
        ];
        let mut cases: Vec<Vec<(u8, u8)>> = numbers.map(<[_]>::to_vec).to_vec();
        cases.push((1..=255).rev().map(|number| (number, 255)).collect());
        cases.push((0..=255).map(|number| (number, 255)).collect());
        // One more than there can be.
        cases.push((1..=255).chain([1]).map(|number| (number, 255)).collect());
        cases.push((0..=255).map(|number| (number, 0)).collect());
        cases.push((0..1_000).map(|_| (1, 1)).collect());
        for numbers in cases {
            let chunks = numbers
                .iter()
                .enumerate()
                .flat_map(|(index, &(number, count))| {
                    let data = index.to_string().repeat(index % 7 + 1);
                    segment(&icc_chunk(number, count, data.as_bytes()))
                });
            let name = format!("{} chunks, {:?}", numbers.len(), numbers.first());
            assert_same_metadata(&name, &jpeg(&chunks.collect::<Vec<_>>(), &[]));
        }
    }

    /// `zune-jpeg` reads a long segment in several parts. What looks like a segment in it is
    /// none, wherever such a part starts.
    #[test]
    fn jpeg_metadata_in_other_segments_does_not_count() {
        for (index, inner) in metadata().iter().enumerate() {
            for (marker, start) in [(0xE1, EXIF), (0xFE, &b""[..])] {
                let inner = segment(inner);
                let mut body = start.to_vec();
                for part in 1..4 {
                    // The marker and the length come before the part.
                    body.resize(part * 4_096 - 4, 1);
                    body.extend(&inner);
                }
                let outer = segment(&(marker, body));
                assert_same_metadata(
                    &format!("segment {index} in {marker:x}"),
                    &jpeg(&outer, &[]),
                );
            }
        }
    }
}
