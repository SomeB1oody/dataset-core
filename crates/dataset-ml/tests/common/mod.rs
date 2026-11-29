//! Shared helpers for the `dataset-ml` integration tests.
//!
//! Loader tests use the checksum helper to check downloaded and replaced files.
//! The helper calls the same SHA-256 check as the loaders.

use dataset_core::DatasetError;
use std::path::Path;

/// Check a file against an expected SHA-256 checksum without regard to letter case.
///
/// # Parameters
///
/// - `path` - Path to the file.
/// - `expected_hex` - Expected checksum in hexadecimal.
///
/// # Returns
///
/// - `bool` - `true` if the checksum matches, or `false` if it differs.
///
/// # Errors
///
/// Returns the error from [`verify_sha256`](dataset_core::verify_sha256) if it cannot read the file.
pub fn file_sha256_matches(path: &Path, expected_hex: &str) -> Result<bool, DatasetError> {
    dataset_core::verify_sha256(path, expected_hex)
}
