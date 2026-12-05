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

See the [`Dataset` implementation docs](https://docs.rs/dataset-core/latest/dataset_core/struct.Dataset.html#implementations) for details and examples.

## Utility Functions

The `utils` feature enables file utilities. See the [`utils` module docs](https://docs.rs/dataset-core/latest/dataset_core/utils/index.html) for the available functions.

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

For examples with downloads, CSV parsing, SHA-256 checks, and multidimensional arrays, see the [`dataset-ml` documentation](https://crates.io/crates/dataset-ml).

## Performance Considerations

- `new` stores the directory path and loader. It does no I/O.
- When the cache is empty, `load` runs the loader. If the loader returns an error, the next call can retry.
- With a cached value, `load` returns a reference without locking, allocation, or I/O.
- You can share a dataset across threads if `T` implements `Send + Sync`. A mutex permits only 1 thread to run the loader at a time.

## License

This project is licensed under the [MIT License](../../LICENSE).
