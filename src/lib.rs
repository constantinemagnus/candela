//! Shared, display-independent XL-View data contracts.

// Single-threaded `wasm32` targets swap rayon's thread pool for a sequential
// stand-in under the same crate name, so upstream decoder files stay unchanged.
#[cfg(target_arch = "wasm32")]
extern crate candela_rayon_seq as rayon;

pub mod color;
pub mod decode;
pub mod memory;
pub mod metadata;
#[cfg(test)]
mod test_utils;
pub mod units;
pub mod zenith_viewer;
