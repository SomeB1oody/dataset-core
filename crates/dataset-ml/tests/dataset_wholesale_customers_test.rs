//! Integration tests for the Wholesale Customers dataset loader.
//!
//! The tests check the loaded data, cache reuse, and replacement of corrupt files.
//! The cache tests cover both shared and mutable access to the loaded table.

#![cfg(feature = "dataset")]

/// Shares file checksum checks across the loader tests.
mod common;

use common::file_sha256_matches;
use dataset_ml::dataset::wholesale_customers::WholesaleCustomers;
use dataset_ml::table::{ColumnData, Table};
use dataset_ml::traits::MlDataset;
use ndarray::Array2;
use std::collections::HashMap;
use std::fs::{File, create_dir_all, remove_dir_all};
use std::io::Write;
use std::path::Path;

/// SHA-256 of the cached Wholesale Customers dataset file.
const WHOLESALE_SHA256: &str = "c3d018c643565b85cee733c4a2ac76dd76e080e857cb23f0ccfcc2e15a6c17ef";

/// The name of the cached dataset file.
const WHOLESALE_FILENAME: &str = "wholesale_customers.csv";

/// Number of clients.
const N_SAMPLES: usize = 440;

/// Number of feature columns.
const N_FEATURES: usize = 8;

/// Sum of each spending column, for columns `2` to `7`.
const SPENDING_SUMS: [f64; 6] = [
    5_280_131.0,
    2_550_357.0,
    3_498_562.0,
    1_351_650.0,
    1_267_857.0,
    670_943.0,
];

/// Count how many rows hold each value of 1 column.
fn value_counts(features: &Array2<f64>, col: usize) -> HashMap<i64, usize> {
    let mut counts = HashMap::new();
    for row in 0..features.nrows() {
        *counts.entry(features[[row, col]] as i64).or_insert(0) += 1;
    }
    counts
}

/// Check the column names and types.
fn assert_wholesale_layout(table: &Table) {
    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), N_FEATURES);
    assert_eq!(
        table.names().collect::<Vec<_>>(),
        WholesaleCustomers::COLUMN_NAMES
    );

    // Every column is numeric. The dataset has no target.
    for column in table.columns() {
        assert!(
            matches!(column.data(), ColumnData::Numeric(_)),
            "column {} should be numeric",
            column.name()
        );
    }
}

/// Assert the Wholesale Customers invariants: the shape, the 2 code domains, the spending domain,
/// and the pinned records.
fn assert_wholesale_semantics(table: &Table) {
    assert_wholesale_layout(table);

    let features = table
        .numeric_matrix(&WholesaleCustomers::COLUMN_NAMES)
        .unwrap();
    assert_eq!(features.shape(), &[N_SAMPLES, N_FEATURES]);

    for row in 0..features.nrows() {
        for col in 0..features.ncols() {
            let value = features[[row, col]];
            assert!(
                value.is_finite(),
                "feature[{}, {}] = {} is not finite",
                row,
                col,
                value
            );
            // Every source value is a whole number, and no client spends a
            // negative amount.
            assert!(
                value.fract() == 0.0 && value > 0.0,
                "feature[{}, {}] = {} is not a positive whole number",
                row,
                col,
                value
            );
        }

        let channel = features[[row, 0]];
        let region = features[[row, 1]];
        assert!(
            channel == 1.0 || channel == 2.0,
            "row {} Channel {} is outside 1..=2",
            row,
            channel
        );
        assert!(
            (1.0..=3.0).contains(&region),
            "row {} Region {} is outside 1..=3",
            row,
            region
        );
    }

    // The 2 codes keep the published balance.
    let channels = value_counts(&features, 0);
    assert_eq!(
        channels[&1], 298,
        "298 clients should use the Horeca channel"
    );
    assert_eq!(
        channels[&2], 142,
        "142 clients should use the Retail channel"
    );

    let regions = value_counts(&features, 1);
    assert_eq!(regions[&1], 77, "77 clients should sit in Lisbon");
    assert_eq!(regions[&2], 47, "47 clients should sit in Oporto");
    assert_eq!(regions[&3], 316, "316 clients should sit in another region");

    // Each spending column sums to its published total.
    for (offset, expected) in SPENDING_SUMS.iter().enumerate() {
        let col = offset + 2;
        let name = WholesaleCustomers::COLUMN_NAMES[col];
        let total: f64 = table
            .column(name)
            .unwrap()
            .as_numeric()
            .unwrap()
            .iter()
            .sum();
        assert_eq!(
            total, *expected,
            "column {} ({}) should sum to {}",
            col, name, expected
        );
    }

    // The first and the last record of the source, pinned value by value.
    assert_eq!(
        features.row(0).to_vec(),
        vec![2.0, 3.0, 12669.0, 9656.0, 7561.0, 214.0, 2674.0, 1338.0]
    );
    assert_eq!(
        features.row(N_SAMPLES - 1).to_vec(),
        vec![1.0, 3.0, 2787.0, 1698.0, 2510.0, 65.0, 477.0, 52.0]
    );

    // A column reached by name agrees with its position in the feature matrix.
    for (col, name) in WholesaleCustomers::COLUMN_NAMES.iter().enumerate() {
        let column = table.column(name).unwrap().as_numeric().unwrap();
        for row in [0usize, 1, 220, N_SAMPLES - 1] {
            assert_eq!(
                column[row],
                features[[row, col]],
                "column {name} disagrees with matrix column {col} at row {row}"
            );
        }
    }
}

#[test]
// Verifies that COLUMN_NAMES names the 8 columns in the source's order.
fn test_wholesale_customers_column_names() {
    assert_eq!(WholesaleCustomers::COLUMN_NAMES.len(), N_FEATURES);
    assert_eq!(
        WholesaleCustomers::COLUMN_NAMES,
        [
            "Channel",
            "Region",
            "Fresh",
            "Milk",
            "Grocery",
            "Frozen",
            "Detergents_Paper",
            "Delicassen",
        ]
    );
}

#[test]
// Verifies that the Wholesale Customers dataset loads with the correct shape,
// code domains, and pinned totals.
fn test_load_wholesale_customers() {
    let download_dir = "./test_load_wholesale_customers"; // The loader creates the directory if necessary.

    let dataset = WholesaleCustomers::new(download_dir);
    assert_wholesale_semantics(dataset.data().unwrap());

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that n_samples() counts the samples of a table with no target.
fn test_wholesale_customers_n_samples() {
    let download_dir = "./test_wholesale_customers_n_samples";

    let dataset = WholesaleCustomers::new(download_dir);
    assert_eq!(WholesaleCustomers::NAME, "wholesale_customers");
    assert!(!dataset.is_loaded());
    assert_eq!(dataset.n_samples().unwrap(), N_SAMPLES);
    assert!(dataset.is_loaded());

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that Wholesale Customers reuses a cached file instead of a new download.
fn test_wholesale_customers_no_need_download() {
    let download_dir = "./test_wholesale_customers_no_need_download";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();

    // The first loader caches the file. The second loader uses the cached file.
    WholesaleCustomers::new(download_dir).data().unwrap();
    assert!(
        file_sha256_matches(
            &download_dir_path.join(WHOLESALE_FILENAME),
            WHOLESALE_SHA256
        )
        .unwrap(),
        "the cached file should match the expected SHA256"
    );

    let dataset = WholesaleCustomers::new(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_SAMPLES);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that the loader detects a corrupt or fake data file and overwrites it
// with the real dataset.
fn test_wholesale_customers_overwrite() {
    let download_dir = "./test_wholesale_customers_overwrite";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();
    {
        let mut fake = File::create(download_dir_path.join(WHOLESALE_FILENAME)).unwrap();
        fake.write_all(b"fake data").unwrap();
    }

    let dataset = WholesaleCustomers::new(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_SAMPLES);

    assert!(
        file_sha256_matches(
            &download_dir_path.join(WHOLESALE_FILENAME),
            WHOLESALE_SHA256
        )
        .unwrap()
    );

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that into_data() returns the owned table and consumes the dataset.
fn test_wholesale_customers_into_data() {
    let download_dir = "./test_wholesale_customers_into_data";

    let dataset = WholesaleCustomers::new(download_dir);
    let mut table = dataset.into_data().unwrap();
    // `into_data` consumes the dataset and returns the owned table.

    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), N_FEATURES);

    // The caller can edit the owned table directly.
    if let Some(ColumnData::Numeric(values)) = table.column_mut("Fresh").map(|c| c.data_mut()) {
        values[0] = 1.0;
    }
    assert_eq!(table.column("Fresh").unwrap().as_numeric().unwrap()[0], 1.0);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that take_data() returns the owned table and leaves the instance reusable.
fn test_wholesale_customers_take_data() {
    let download_dir = "./test_wholesale_customers_take_data";

    let mut dataset = WholesaleCustomers::new(download_dir);
    let table = dataset.take_data().unwrap();

    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), N_FEATURES);

    // `take_data` clears the in-memory table. The next load uses the cached file.
    assert!(!dataset.is_loaded());
    let table = dataset.data().unwrap();
    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), N_FEATURES);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Checks that `get_data` returns a cached reference only after a load.
fn test_wholesale_customers_get_data() {
    let download_dir = "./test_wholesale_customers_get_data";

    let dataset = WholesaleCustomers::new(download_dir);
    // Before a load, `get_data` returns `None` without a download.
    assert!(dataset.get_data().is_none());

    dataset.data().unwrap();
    let table = dataset.get_data().unwrap();
    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), N_FEATURES);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that get_data_mut() edits the cached table in place.
fn test_wholesale_customers_get_data_mut() {
    let download_dir = "./test_wholesale_customers_get_data_mut";

    let mut dataset = WholesaleCustomers::new(download_dir);
    // Before a load, `get_data_mut` returns `None` without a download.
    assert!(dataset.get_data_mut().is_none());

    // get_data_mut() takes the logarithm of the first client's `Fresh` spending
    // in place, with no clone and no reload.
    dataset.data().unwrap();
    if let Some(table) = dataset.get_data_mut()
        && let Some(ColumnData::Numeric(values)) = table.column_mut("Fresh").map(|c| c.data_mut())
    {
        values[0] = values[0].ln();
    }

    // The cached table keeps the edit.
    let table = dataset.data().unwrap();
    let fresh = table.column("Fresh").unwrap().as_numeric().unwrap();
    assert_eq!(fresh[0], 12669f64.ln());
    assert_eq!(fresh[1], 7057.0, "the second row should stay untouched");

    remove_dir_all(download_dir).unwrap();
}
