[简体中文](https://github.com/SomeB1oody/dataset-core/blob/master/crates/dataset-ml/README.zh-CN.md) | English

# dataset-ml

`dataset-ml` loads common machine learning datasets with [`dataset-core`](https://crates.io/crates/dataset-core).

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/)
[![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/)
[![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE)
[![crates.io](https://img.shields.io/crates/v/dataset-ml.svg)](https://crates.io/crates/dataset-ml)
[![CI](https://img.shields.io/github/actions/workflow/status/SomeB1oody/dataset-core/ci.yml?branch=master&label=CI)](https://github.com/SomeB1oody/dataset-core/actions/workflows/ci.yml)

## Overview

Each loader downloads its data source when you first request data and the storage directory has no valid copy.
The loader retries some temporary network failures.
It checks the source against a fixed SHA-256 hash.

The loader parses the data into named, typed columns.
It keeps the resulting `Table` in memory with `dataset_core::Dataset<T, E>`.
Later calls can borrow that table without file access.

The [`preprocessing`](#preprocessing) module provides row splits, feature scaling, one-hot encoding, and label encoding.
The [`traits`](https://docs.rs/dataset-ml/latest/dataset_ml/traits/index.html) module provides a common interface for loaders.

## Installation

```toml
[dependencies]
dataset-ml = "0.5"
```

## Feature flags

| Feature | Default | What it enables |
|---------|---------|-----------------|
| `dataset` | Yes | Built-in loaders, their crate-root re-exports, and `DOWNLOAD_RETRIES`. |
| `preprocessing` | Yes | Seeded splits, feature scaling, one-hot encoding, and label encoding. |

## Datasets

The [dataset overview on docs.rs](https://docs.rs/dataset-ml/latest/dataset_ml/dataset/index.html#datasets) lists each dataset's sample count, feature count, and task type.

## Usage

```rust
use dataset_ml::Iris;

fn main() {
    let iris = Iris::new("./data");

    // Load the table on first access.
    let table = iris.data().unwrap();

    assert_eq!(table.n_samples(), 150);
    assert_eq!(table.n_columns(), 5);

    // Build a matrix from the feature columns.
    let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();
    assert_eq!(features.shape(), &[150, 4]);

    // Read the species column by name.
    let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();
    assert_eq!(species[0], "setosa");
}
```

Every loader provides these 6 methods.

- `new(storage_dir)` creates a loader without file access. Some loaders also provide `new_test`, `new_all`, or `new_full` to select a subset.
- `data()` loads the table if needed and returns a shared reference.
- `get_data()` and `get_data_mut()` borrow the cached table without loading it.
- `into_data()` and `take_data()` load the table if needed and move it out of the cache. `into_data()` consumes the loader. `take_data()` leaves the loader ready for reuse.

## The `Table`

Every loader returns a `Table`. Each `Column` has a name and a `ColumnData` value.

| `ColumnData` | Data per sample |
|--------------|-----------------|
| `Numeric` | 1 `f64` value. Some loaders use `NaN` for missing values. |
| `Integer` | 1 `i64` value. |
| `String` | 1 string. A loader can map a source code to a readable label. |
| `Bytes` | 1 fixed-width row of `u8` values, such as image pixels. |

Most loaders list feature columns in `FEATURE_NAMES`. The loaders with labels use `TARGET` for 1 label or `TARGET_NAMES` for multiple labels.
Use a column name to read any column directly.

```rust
use dataset_ml::Iris;

fn main() {
    let iris = Iris::new("./data");
    let table = iris.data().unwrap();

    // Print the name and type of each column.
    for column in table.columns() {
        println!("{} {}", column.name(), column.data().kind());
    }

    // Build a matrix from the feature columns.
    let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();

    assert_eq!(features.shape(), &[150, 4]);

    // Choose the column order for the matrix.
    let petals = table.numeric_matrix(&["petal_width", "petal_length"]).unwrap();

    assert_eq!(petals.shape(), &[150, 2]);

    // Read the species names as strings.
    let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();
    assert_eq!(species.len(), 150);
}
```

## Preprocessing

Use `dataset_ml::preprocessing` to prepare model inputs.
See the [preprocessing module documentation](https://docs.rs/dataset-ml/latest/dataset_ml/preprocessing/index.html) for details.

## Performance Considerations

- The first load finds or downloads the source, checks its SHA-256 hash, parses the records, and caches the table.
- Later calls to `data()` borrow the cached table without allocation or file access.
- Each call to `numeric_matrix()` allocates a matrix. Keep the result if you need it again.
- `take_data()` and `into_data()` move the table without cloning it. `get_data_mut()` edits the cached table in place.
- A valid copy in the storage directory lets a later run load the data without network access.

## License

This project is licensed under the [MIT License](../../LICENSE).
