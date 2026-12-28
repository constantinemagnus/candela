use std::io::Cursor;
use std::time::{Duration, Instant};

use exif::experimental::Writer;
use exif::{Error, Field, In, Value};

use super::*;
use crate::metadata::FIELD_TAGS;

/// The tag, the type, the number of values, and the value or its offset.
type Entry = (u16, u16, u32, u32);

/// The first directory follows.
const HEADER: &[u8] = b"II\x2a\0\x08\0\0\0";
const EXIF_POINTER: u16 = 0x8769;
const ISO: u16 = 0x8827;

/// Checks that a block gives the same values and errors as with `kamadak-exif`, and
/// returns the number of errors. `None` if both refuse it.
fn compare(data: &[u8]) -> Option<usize> {
    let expected = exif::Reader::new()
        .continue_on_error(true)
        .read_raw(data.to_vec());
    let (expected, errors) = match expected {
        Ok(expected) => (expected, Vec::new()),
        Err(Error::PartialResult(partial)) => partial.into_inner(),
        Err(error) => {
            let refused = ExifBlock::read(data, &[]).err();
            assert_eq!(refused, Some(&*error.to_string()), "{data:?}");
            return None;
        }
    };
    let tags = [&FIELD_TAGS[..], &[Tag::MakerNote]].concat();
    let block = ExifBlock::read(data, &tags).expect("a valid header");
    let listed: Vec<_> = errors.iter().take(3).map(ToString::to_string).collect();
    assert_eq!(block.listed_errors, listed, "{data:?}");
    assert_eq!(block.error_count, errors.len(), "{data:?}");
    for tag in tags {
        let value = block.value(tag);
        let expected = expected.get_field(tag, In::PRIMARY);
        assert_eq!(value.is_some(), expected.is_some(), "{tag} in {data:?}");
        let (Some(value), Some(expected)) = (value, expected) else {
            continue;
        };
        assert_same(value, &expected.value, || format!("{tag} in {data:?}"));
    }
    Some(errors.len())
}

fn assert_same(value: ExifValue, expected: &Value, name: impl Fn() -> String) {
    let texts = match expected {
        Value::Ascii(texts) => Some(texts.join(&0)),
        _ => None,
    };
    let text = value
        .text()
        .map(|text| text.strip_suffix(&[0]).unwrap_or(text));
    assert_eq!(text, texts.as_deref(), "{}", name());
    let bytes = match expected {
        Value::Byte(bytes) | Value::Undefined(bytes, _) => Some(&bytes[..]),
        _ => None,
    };
    assert_eq!(value.opaque(), bytes, "{}", name());
    assert_eq!(value.unsigned(), expected.get_uint(0), "{}", name());
    let fractions = match expected {
        Value::Rational(values) => Some(values.iter().map(|v| (v.num, v.denom)).collect()),
        _ => None,
    };
    let found = value.rationals().map(Iterator::collect::<Vec<_>>);
    assert_eq!(found, fractions, "{}", name());
    let fractions = match expected {
        Value::SRational(values) => Some(values.iter().map(|v| (v.num, v.denom)).collect()),
        _ => None,
    };
    let found = value.signed_rationals().map(Iterator::collect::<Vec<_>>);
    assert_eq!(found, fractions, "{}", name());
}

/// Numbers that look random and are the same in every run.
struct Numbers(u32);

impl Numbers {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        usize_from_u32(self.0) % limit
    }

    fn value(&mut self) -> Value {
        let count = [0, 1, 1, 1, 2, 3, 9][self.below(7)];
        let kind = self.below(12);
        let mut number = || u32::try_from(self.below(1 << 20)).expect("20 bits");
        let mut numbers: Vec<u32> = (0..count).map(|_| number()).collect();
        let bytes = || numbers.iter().map(|v| v.to_le_bytes()[0]).collect();
        let pairs = || numbers.iter().map(|&v| (v, v % 7));
        match kind {
            0 => Value::Byte(bytes()),
            1 => Value::Undefined(bytes(), 0),
            2 => Value::Short(numbers.iter().map(|&v| (v % 9_999) as u16).collect()),
            3 => Value::Long(numbers),
            4 | 5 => Value::Rational(pairs().map(Into::into).collect()),
            6 => Value::SRational(
                pairs()
                    .map(|(a, b)| (-a.cast_signed(), b.cast_signed()).into())
                    .collect(),
            ),
            7 => Value::Double(numbers.iter().map(|&v| v.into()).collect()),
            _ => {
                numbers.push(1);
                let text = |v: &u32| format!("Text {v} \u{e9}").into_bytes();
                Value::Ascii(numbers.iter().map(text).collect())
            }
        }
    }

    /// A photo with values of any type, and a thumbnail.
    fn block(&mut self) -> Vec<u8> {
        let tags = [
            &FIELD_TAGS[..],
            &[Tag::MakerNote, Tag::InteroperabilityIndex],
        ]
        .concat();
        let mut fields = Vec::new();
        for ifd_num in [In::PRIMARY, In::THUMBNAIL] {
            for &tag in &tags {
                if fields.is_empty() || self.below(3) > 0 {
                    let value = self.value();
                    fields.push(Field {
                        tag,
                        ifd_num,
                        value,
                    });
                }
            }
        }
        let mut writer = Writer::new();
        for field in &fields {
            writer.push_field(field);
        }
        let mut file = Cursor::new(Vec::new());
        let is_little_endian = self.below(2) == 0;
        writer.write(&mut file, is_little_endian).expect("EXIF");
        file.into_inner()
    }

    /// A small block of directories that can lie on top of each other.
    fn tangle(&mut self) -> Vec<u8> {
        const TAGS: [u16; 8] = [EXIF_POINTER, 0x8825, 0xA005, 0x0112, 0x010F, ISO, 0x927C, 2];
        let mut data = HEADER.to_vec();
        for _ in 0..4 {
            let entries = self.below(4);
            data.extend([entries.to_le_bytes()[0], 0]);
            for _ in 0..entries {
                let kind = self.below(14).to_le_bytes()[0];
                data.extend(TAGS[self.below(TAGS.len())].to_le_bytes());
                data.extend([kind, 0, self.below(4).to_le_bytes()[0], 0, 0, 0]);
                data.extend([self.below(160).to_le_bytes()[0], 0, 0, 0]);
            }
            let next = [0, 0, self.below(160)][self.below(3)];
            data.extend([next.to_le_bytes()[0], 0, 0, 0]);
        }
        data
    }
}

#[test]
fn exif_is_read_like_kamadak_exif_reads_it() {
    let mut numbers = Numbers(1);
    let common = include_bytes!("../../../tests/fixtures/jxl/exif-common.raw");
    // After the offset of the header.
    let mut blocks = vec![common[4..].to_vec()];
    blocks.extend((0..3).map(|_| numbers.block()));
    for block in &blocks {
        assert_eq!(compare(block), Some(0));
        for length in 0..block.len() {
            compare(&block[..length]);
        }
        let mut broken = block.clone();
        for index in 0..block.len() {
            for bits in [0xFF, 1 << numbers.below(8)] {
                broken[index] ^= bits;
                compare(&broken);
                broken[index] ^= bits;
            }
        }
    }

    let mut errors = 0;
    for _ in 0..5_000 {
        errors += usize::from(compare(&numbers.tangle()) != Some(0));
    }
    assert!((1_000..4_500).contains(&errors), "{errors}");
}

/// A directory, and the offset of the next one.
fn directory(entries: &[Entry], next: u32) -> Vec<u8> {
    let mut data = u16::try_from(entries.len())
        .expect("16 bits")
        .to_le_bytes()
        .to_vec();
    for &(tag, kind, count, value) in entries {
        data.extend([tag, kind].map(u16::to_le_bytes).as_flattened());
        data.extend([count, value].map(u32::to_le_bytes).as_flattened());
    }
    data.extend(next.to_le_bytes());
    data
}

#[test]
fn only_so_many_exif_directories_are_read() {
    // Eight images, each with all the directories that it can have.
    let photo = |images: u32| {
        let mut data = HEADER.to_vec();
        for index in 1..=images {
            let start = u32::try_from(data.len()).expect("small");
            // Three directories with one entry follow the one with two.
            let [exif, gps, interop, next] = [0, 18, 36, 54].map(|offset| start + 30 + offset);
            let next = if index == images { 0 } else { next };
            data.extend(directory(
                &[(EXIF_POINTER, 4, 1, exif), (0x8825, 4, 1, gps)],
                next,
            ));
            data.extend(directory(&[(0xA005, 4, 1, interop)], 0));
            data.extend(directory(&[(1, 2, 2, 0)], 0));
            data.extend(directory(&[(1, 2, 2, 0)], 0));
        }
        data
    };
    let all = photo(8);
    assert_eq!(compare(&all), Some(0));
    let block = ExifBlock::read(&all, &[]).expect("EXIF");
    assert_eq!(block.directories.len(), MAX_DIRECTORIES);
    assert_eq!(compare(&photo(9)), Some(1));

    // More of them only if one image points to several of a kind. The last one counts.
    let read_iso = |directories: u32| {
        let start = |index| 8 + 2 + directories * 12 + 4 + index * 18;
        let pointers: Vec<_> = (0..directories)
            .map(|index| (EXIF_POINTER, 4, 1, start(index)))
            .collect();
        let mut data = [HEADER, &directory(&pointers, 0)].concat();
        for index in 0..directories {
            data.extend(directory(&[(ISO, 3, 1, index)], 0));
        }
        let block = ExifBlock::read(&data, &[Tag::PhotographicSensitivity]).expect("EXIF");
        let iso = block.value(Tag::PhotographicSensitivity).expect("ISO");
        (iso.unsigned(), block.errors())
    };
    assert_eq!(read_iso(31), (Some(30), None));
    let error = "partially parsed EXIF: Too many IFDs, Too many IFDs, Too many IFDs, and 2 more";
    assert_eq!(read_iso(36), (Some(30), Some(error.to_owned())));
}

/// Only the first number of a pointer matters. The bound just tells milliseconds from
/// the many seconds that reading all of them takes.
#[test]
fn long_exif_pointers_are_read_quickly() {
    const NUMBERS: u32 = 1 << 19;
    let start = 8 + 2 + u32::from(u16::MAX) * 12 + 4;
    let pointers = vec![(EXIF_POINTER, 4, NUMBERS, start); u16::MAX.into()];
    // The first one is the directory that they are in.
    let mut numbers = vec![0; usize_from_u32(NUMBERS) * 4];
    numbers[0] = 8;
    let data = [HEADER, &directory(&pointers, 0), &numbers].concat();
    let started = Instant::now();
    let block = ExifBlock::read(&data, &FIELD_TAGS).expect("EXIF");
    let elapsed = started.elapsed();
    assert_eq!(block.error_count, usize::from(u16::MAX));
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
}
