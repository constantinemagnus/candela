#![forbid(unsafe_code)]

//! USB HID keyboard usage IDs (zenith `key-event.physical-code`), layout-independent.

pub const B: u32 = 0x05;
pub const F: u32 = 0x09;
pub const H: u32 = 0x0B;
pub const I: u32 = 0x0C;
pub const L: u32 = 0x0F;
pub const O: u32 = 0x12;
pub const Q: u32 = zenith_egui::hid::Q;
pub const DIGIT_1: u32 = 0x1E;
pub const DIGIT_0: u32 = 0x27;
pub const ESC: u32 = zenith_egui::hid::ESC;
pub const MINUS: u32 = 0x2D;
/// `=` / `+` (shifted) on US-style layouts.
pub const EQUALS: u32 = 0x2E;
pub const LEFT_BRACKET: u32 = 0x2F;
pub const RIGHT_BRACKET: u32 = 0x30;
pub const BACKSLASH: u32 = 0x31;
pub const RIGHT: u32 = 0x4F;
pub const LEFT: u32 = 0x50;
pub const KP_MINUS: u32 = 0x56;
pub const KP_PLUS: u32 = 0x57;
pub const KP_1: u32 = 0x59;
pub const KP_0: u32 = 0x62;
