# Changelog for `dataset-core`

This file lists notable changes to the `dataset-core` crate by release.

## [0.6.0] - 2026-08-13

### Added

- `DatasetError::unknown_column(dataset_name, column_name)` creates `DataFormatErrorKind::UnknownColumn` inside a data format error.
  This error identifies a column that the dataset does not have.
  For example, the data format detail is ``[iris] no column named `foo` ``.
- `DatasetError::column_type_mismatch(dataset_name, column_name, expected, actual)` creates `DataFormatErrorKind::ColumnTypeMismatch` inside a data format error.
  This error identifies a column whose values have the wrong type for the operation.
  For example, the data format detail is ``[iris] column `species` holds `string` values, expected `numeric` ``.
- **Breaking change.** The 2 new variants extend `DataFormatErrorKind`.
  If your `match` lists all variants, add an arm for each new variant or add a `_` arm.

## [0.5.0] - 2026-08-02

### Added

- `Dataset::load_mut` loads the dataset if necessary. It returns a mutable reference to the cached value.
- `sha256_file` computes a file's SHA-256 hash as 64 lowercase hexadecimal digits.
  `verify_sha256` compares the hash with an expected value and ignores case.
- `read_latin1` decodes each byte as the Latin-1 character with the same value.
  This preserves all bytes in text collections such as 20 Newsgroups and Movie Review Polarity.
- `download_to_with_retries` can retry a failed request up to the specified limit.
  It doubles the delay before each additional retry. Set `retries` to `0` to make 1 attempt.

The `utils` feature makes these 4 file utilities available from the crate root.

### Fixed

- An internal mutex now permits only 1 thread to run the loader at a time.
  Concurrent callers share the first successful result.
  Before this change, each thread that found the cache empty could start the same download.
  `load` still returns a cached value without locking.
  It leaves the cache empty after an error so a later call can retry.

### Tests

- Added 12 integration tests in `tests/dataset_test.rs`.
  A test uses 16 threads to check that concurrent calls share 1 successful load.
  Another test checks that a failed load leaves the cache empty.

## [0.4.0] - 2026-07-17

### Added

- `untar` extracts a tar archive. `untar_gz` extracts a gzip-compressed tar (`.tar.gz` or `.tgz`) archive.
  `untar_gz` creates no intermediate tar file. Both functions use the Rust `tar` crate.
- `gunzip` decompresses a `.gz` file into an output file.
  It processes the data in chunks with the Rust `flate2` crate.

Enable the `utils` feature to use these functions.

## [0.3.0] - 2026-06-01

### Changed

- **Breaking change.** `Dataset<T>` becomes `Dataset<T, E>`.
  Pass the loader to `new(dir, loader)`. Call `load()` without passing a loader.
- **Breaking change.** Removed `create_temp_dir` and `file_sha256_matches` from the public API.
  Use `acquire_dataset` to create a temporary directory and verify the SHA-256 hash.
  It renames the prepared file to move it to the final path.
- When the caller omits the output name, `download_to` takes the text after the last `/` in the URL.
  It removes any query or fragment from that text and returns an error if the result is empty.

### Added

- `set_loader` replaces the stored loader. `invalidate` clears the cache.
- `into_inner` and `take` move the cached value out of the container.
- `get` and `get_mut` borrow the cached value without loading it. Use `get_mut` to edit the value.

## [0.2.0] - 2026-05-27

### Changed

- Split the project into a Cargo workspace. `dataset-core` now contains `Dataset`, `utils`, and `error`.
  The built-in loaders moved to [`dataset-ml`](https://crates.io/crates/dataset-ml).
  This release removed the `datasets` feature.
- Simplified the `DataFormatError` structures. Error messages no longer include the formatted record data.

## [0.1.0] - 2026-04-11

### Added

- The first release includes `Dataset` for lazy loading and caching. This type came from `rustyml-dataset`.
- The `utils` feature adds helpers for downloads, ZIP extraction, SHA-256 checks, and temporary directories.
  These helpers support a shared download and validation process. The download helper uses `ureq`.
- The `error` module provides structured errors through `thiserror`.
