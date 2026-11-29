[简体中文](https://github.com/SomeB1oody/dataset-core/blob/master/crates/dataset-ml/README.zh-CN.md) | English

# dataset-ml

`dataset-ml` loads common machine learning datasets with [`dataset-core`](https://crates.io/crates/dataset-core).

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/) [![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/) [![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE) [![crates.io](https://img.shields.io/crates/v/dataset-ml.svg)](https://crates.io/crates/dataset-ml)

[![CI](https://img.shields.io/github/actions/workflow/status/SomeB1oody/dataset-core/ci.yml?branch=master&label=CI)](https://github.com/SomeB1oody/dataset-core/actions/workflows/ci.yml)

## Overview

Each loader downloads its data source when you first request data and the storage directory has no valid copy.
The loader retries some temporary network failures.
It checks the source against a fixed SHA-256 hash.

The loader parses the data into named, typed columns.
It keeps the resulting `Table` in memory with `dataset_core::Dataset<T, E>`.
Later calls can borrow that table without file access.

The [`preprocessing`](#preprocessing) module provides row splits, feature scaling, one-hot encoding, and label encoding.
The [`traits`](#the-mldataset-trait) module provides a common interface for loaders.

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

The `table` and `traits` modules are always available.
You can use `Table` and implement `MlDataset` with both features off.

To enable only the built-in loaders, turn off the default features and select `dataset`.

```toml
[dependencies]
dataset-ml = { version = "0.5", default-features = false, features = ["dataset"] }
```

With `dataset` off, the only direct dependencies are `dataset-core` and `ndarray`.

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

`Table::new` checks these conditions.

- The table has at least 1 column and 1 sample.
- All columns hold the same number of samples.
- Each column has a different name.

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

`numeric_matrix` builds a new matrix in the requested column order.
It converts integer values to `f64` and expands each byte row into numeric columns.
It returns an error for a string column.

## The `MlDataset` trait

All built-in loaders implement `dataset_ml::traits::MlDataset`.
Use the trait to share code across loader types.

```rust
use dataset_ml::traits::MlDataset;
use dataset_ml::{Iris, SmsSpam};

fn describe<D: MlDataset>(dataset: &D) -> String {
    format!("{} ({} samples)", D::NAME, dataset.n_samples().unwrap())
}

fn main() {
    println!("{}", describe(&Iris::new("./data")));     // iris (150 samples)
    println!("{}", describe(&SmsSpam::new("./data")));  // sms_spam (5574 samples)
}
```

| Method | Description |
|--------|-------------|
| `load()` / `load_mut()` | Load if needed and borrow the table. Use `load_mut()` to edit it in place. |
| `peek()` | Borrow the cached table without loading it. |
| `unload()` | Remove and return the cached table if present. |
| `n_samples()` | Load if needed and return the sample count. |
| `is_loaded()` / `storage_dir()` | Check the cache state or read the storage path without loading data. |
| `invalidate()` | Drop the in-memory cache. |

The trait and the loader methods use the same cache.

## Preprocessing

Use `dataset_ml::preprocessing` to prepare model inputs. The same seed gives the same split for the same inputs.
The `preprocessing` feature adds no dependencies.
The example uses `ndarray::Axis`. Add `ndarray = "0.17"` to your Cargo dependencies to run it.

```rust
use dataset_ml::preprocessing::{apply_scaler, label_encode, standardize, stratified_split};
use dataset_ml::Iris;
use ndarray::Axis;

fn main() {
    let iris = Iris::new("./data");
    let table = iris.data().unwrap();

    let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();
    let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();

    // Keep the species proportions close in both sets.
    let (train, test) = stratified_split(species.as_slice().unwrap(), 0.2, 42).unwrap();

    // Fit the scaler on the training rows.
    let (train_x, scaler) = standardize(&features.select(Axis(0), &train)).unwrap();
    // Apply the same scaler to the test rows.
    let test_x = apply_scaler(&features.select(Axis(0), &test), &scaler).unwrap();
    let (train_codes, classes) = label_encode(&species.select(Axis(0), &train)).unwrap();

    assert_eq!(train_x.nrows(), 120);
    assert_eq!(test_x.nrows(), 30);
    assert_eq!(train_codes.len(), 120);
    assert_eq!(classes.len(), 3);
}
```

| Function | Purpose |
|----------|---------|
| `train_test_split(n, ratio, seed)` | Shuffle row indices and split them into training and test sets. |
| `stratified_split(labels, ratio, seed)` | Split row indices by class to keep class proportions close. |
| `k_fold_indices(n, k, seed)` | Return `k` pairs of training and validation indices. Each row appears in validation once. |
| `shuffled_indices(n, seed)` | Return a seeded shuffle of `0..n`. |
| `standardize` / `min_max_scale` | Scale numeric columns and return the fitted `Scaler`. |
| `apply_scaler(features, &scaler)` | Apply an existing scaler to new rows. |
| `one_hot_encode(categorical, names)` | Expand categorical columns into indicator columns. |
| `label_encode(labels)` / `class_counts` | Assign codes from `0..n_classes` or count samples by class. |

Splits return row indices. Use the same indices for the features and labels to keep rows aligned.
Use ndarray's `select(Axis(0), &indices)` to copy the selected rows into an array.

Scalers calculate statistics from finite values and leave `NaN` entries unchanged.
For example, missing measurements in `Titanic`, `PalmerPenguins`, and `HeartDisease` remain `NaN` after scaling.

## Performance Considerations

- The first load finds or downloads the source, checks its SHA-256 hash, parses the records, and caches the table.
- Later calls to `data()` borrow the cached table without allocation or file access.
- Each call to `numeric_matrix()` allocates a matrix. Keep the result if you need it again.
- `take_data()` and `into_data()` move the table without cloning it. `get_data_mut()` edits the cached table in place.
- A valid copy in the storage directory lets a later run load the data without network access.

## License

This project uses the MIT License. See [LICENSE](../../LICENSE) for details.

## Author

**SomeB1oody** ([stanyin64@gmail.com](mailto:stanyin64@gmail.com))
