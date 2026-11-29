[简体中文](https://github.com/SomeB1oody/dataset-core/blob/master/crates/dataset-core/README.zh-CN.md) | English

# dataset-core

A generic, thread-safe dataset container with lazy loading and caching for Rust.

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/) [![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/) [![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE) [![crates.io](https://img.shields.io/crates/v/dataset-core.svg)](https://crates.io/crates/dataset-core)

[![CI](https://img.shields.io/github/actions/workflow/status/SomeB1oody/dataset-core/ci.yml?branch=master&label=CI)](https://github.com/SomeB1oody/dataset-core/actions/workflows/ci.yml)

## Overview

`dataset-core` provides `Dataset<T, E>`, which stores a directory path and a loader.
The loader can read local files, download remote files, query a database, or generate data in memory.
`T` is the type of the loaded value. `E` is the type of the loader error.

`load` uses `OnceLock` to cache the first successful result.
Later calls return a reference to the cached value.

## Installation

For the dataset container only, add this dependency.

```toml
[dependencies]
dataset-core = "0.6"
```

To also use the file utilities, enable the `utils` feature.

```toml
[dependencies]
dataset-core = { version = "0.6", features = ["utils"] }
```

## Feature Flags

| Feature | API | Extra dependencies |
|---|---|---|
| None | `Dataset<T, E>` | None |
| `utils` | File utilities and error types | `ureq`, `zip`, `flate2`, `tar`, `tempfile`, `sha2`, `thiserror` |

## Core Usage

```rust
use dataset_core::Dataset;

fn sample_loader(_dir: &str) -> Result<Vec<String>, std::io::Error> {
    // A file loader can read or download files from this directory.
    Ok(vec!["hello".to_string(), "world".to_string()])
}

fn main() {
    let ds = Dataset::new("./my_data", sample_loader);

    // The first successful load fills the cache.
    let data = ds.load().unwrap();
    assert_eq!(data.len(), 2);

    // Later calls return the same reference.
    let data_again = ds.load().unwrap();
    assert!(std::ptr::eq(data, data_again));
}
```

### `Dataset<T, E>` API

| Method | Return type | Purpose |
|---|---|---|
| `new(dir, loader)` | `Dataset<T, E>` | Store the directory path and loader. |
| `load()` | `Result<&T, E>` | Run the loader if the cache is empty. Return a reference to the cached value. |
| `load_mut()` | `Result<&mut T, E>` | Load if necessary and return a mutable reference to the cached value. |
| `get()` | `Option<&T>` | Borrow the cached value without calling the loader. |
| `get_mut()` | `Option<&mut T>` | Borrow the cached value for edits without calling the loader. |
| `take()` | `Option<T>` | Move out the cached value and leave the container available for reuse. |
| `into_inner()` | `Option<T>` | Consume the container and move out the cached value. |
| `set_loader(loader)` | `()` | Replace the loader and clear the cache. |
| `invalidate()` | `()` | Clear the cache and keep the current loader. |
| `is_loaded()` | `bool` | Check if the cache contains a value. |
| `storage_dir()` | `&str` | Get the directory path that the loader receives. |

## Utility Functions

Enable the `utils` feature to use these functions from the crate root or the `utils` module.

| Function | Purpose |
|---|---|
| `download_to` | Download a remote file into a directory. |
| `download_to_with_retries` | Retry failed download requests with a delay that doubles after each retry. |
| `unzip` | Extract a ZIP archive. |
| `gunzip` | Decompress the first gzip member into an output file. |
| `untar` | Extract a tar (`.tar`) archive into a directory. |
| `untar_gz` | Extract a gzip-compressed tar (`.tar.gz` or `.tgz`) archive without writing an intermediate tar file. |
| `sha256_file` | Compute a file's SHA-256 hash as lowercase hexadecimal digits. |
| `verify_sha256` | Compare a file's SHA-256 hash with an expected value. The comparison ignores case. |
| `read_latin1` | Read a file as Latin-1 text. Each byte maps to the Unicode character with the same value. |
| `acquire_dataset` | Reuse a valid cached file or prepare a new file. For a new file, check its hash if specified and move it into place. |

## Building Your Own Dataset

Wrap `Dataset<T, E>` in a custom type to give your dataset its own API.
This example reads labels from `labels.txt` in the storage directory when you call `data`.

```rust
use dataset_core::Dataset;
use std::io;

type Records = (Vec<f64>, Vec<String>);

pub struct MyDataset {
    inner: Dataset<Records, io::Error>,
}

impl MyDataset {
    pub fn new(storage_dir: &str) -> Self {
        Self {
            inner: Dataset::new(storage_dir, |dir| {
                let labels = std::fs::read_to_string(
                    std::path::Path::new(dir).join("labels.txt"),
                )?;
                Ok((vec![1.0, 2.0], labels.lines().map(str::to_owned).collect()))
            }),
        }
    }

    pub fn data(&self) -> Result<&Records, io::Error> {
        self.inner.load()
    }
}
```

For examples with downloads, CSV parsing, SHA-256 checks, and multidimensional arrays, see [`dataset-ml`](https://crates.io/crates/dataset-ml).

## Performance Considerations

- `new` stores the directory path and loader. It does no I/O.
- When the cache is empty, `load` runs the loader. If the loader returns an error, the next call can retry.
- With a cached value, `load` returns a reference without locking, allocation, or I/O.
- You can share a dataset across threads if `T` implements `Send + Sync`. A mutex permits only 1 thread to run the loader at a time.

## License

This project uses the MIT License. See [LICENSE](../../LICENSE) for details.

## Author

**SomeB1oody** [stanyin64@gmail.com](mailto:stanyin64@gmail.com)
