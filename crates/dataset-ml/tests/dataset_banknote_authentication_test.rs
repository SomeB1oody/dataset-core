//! Integration tests for the Banknote Authentication dataset loader.
//!
//! The tests check the loaded data, cache reuse, and replacement of corrupt files.
//! The cache tests cover both shared and mutable access to the loaded table.

#![cfg(feature = "dataset")]

/// Shares file checksum checks across the loader tests.
mod common;

use common::file_sha256_matches;
use dataset_core::utils::{download_to, unzip};
use dataset_ml::dataset::banknote_authentication::*;
use dataset_ml::table::{ColumnData, Table};
use std::fs::{File, copy, create_dir_all, remove_dir_all};
use std::io::Write;
use std::path::Path;

/// Source URL and SHA-256 checksum used by the loader.
const BANKNOTE_AUTHENTICATION_URL: &str =
    "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip";
const BANKNOTE_AUTHENTICATION_SHA256: &str =
    "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9";

/// The Banknote Authentication dataset has this many samples.
const N_SAMPLES: usize = 1372;

/// The 5 column names, in source order.
const COLUMN_NAMES: [&str; 5] = ["variance", "skewness", "curtosis", "entropy", "class"];

/// Check the column names and types.
fn assert_banknote_authentication_schema(table: &Table) {
    assert_eq!(table.n_columns(), 5);
    assert_eq!(table.names().collect::<Vec<_>>(), COLUMN_NAMES);

    // The named constants agree with the source column order.
    assert_eq!(BanknoteAuthentication::FEATURE_NAMES, COLUMN_NAMES[..4]);
    assert_eq!(BanknoteAuthentication::TARGET, COLUMN_NAMES[4]);

    for name in &COLUMN_NAMES[..4] {
        let column = table.column(name).unwrap();
        assert!(
            matches!(column.data(), ColumnData::Numeric(_)),
            "feature {name} should be numeric"
        );
    }

    let class = table.column(BanknoteAuthentication::TARGET).unwrap();
    assert!(matches!(class.data(), ColumnData::Integer(_)));
}

/// Check the schema, the counts of the 2 class codes, and the numeric features for finite values.
fn assert_banknote_authentication_semantics(table: &Table) {
    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_banknote_authentication_schema(table);

    let features = table
        .numeric_matrix(&BanknoteAuthentication::FEATURE_NAMES)
        .unwrap();
    assert_eq!(features.shape(), &[N_SAMPLES, 4]);

    // Labels are the raw `0`/`1` codes, and both classes are present with the
    // documented per-class counts.
    let labels = table
        .column(BanknoteAuthentication::TARGET)
        .unwrap()
        .as_integer()
        .unwrap();
    assert_eq!(labels.len(), N_SAMPLES);
    let mut zeros = 0usize;
    let mut ones = 0usize;
    for (i, &label) in labels.iter().enumerate() {
        match label {
            0 => zeros += 1,
            1 => ones += 1,
            other => panic!("labels[{i}] = {other} is not a known class"),
        }
    }
    assert_eq!(zeros, 762, "expected 762 samples of class 0");
    assert_eq!(ones, 610, "expected 610 samples of class 1");

    for row in 0..features.nrows() {
        for col in 0..features.ncols() {
            let val = features[[row, col]];
            assert!(
                val.is_finite(),
                "feature[{}, {}] = {} is not finite",
                row,
                col,
                val
            );
        }
    }
}

#[test]
fn test_load_banknote_authentication() {
    let download_dir = "./test_load_banknote_authentication"; // The loader creates the directory if necessary.

    let dataset = BanknoteAuthentication::new(download_dir);
    assert_banknote_authentication_semantics(dataset.data().unwrap());

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_banknote_authentication_columns_agree_with_the_matrix() {
    let download_dir = "./test_banknote_authentication_columns_agree_with_the_matrix";

    let dataset = BanknoteAuthentication::new(download_dir);
    let table = dataset.data().unwrap();
    let features = table
        .numeric_matrix(&BanknoteAuthentication::FEATURE_NAMES)
        .unwrap();

    for (col, name) in COLUMN_NAMES[..4].iter().enumerate() {
        let column = table.column(name).unwrap().as_numeric().unwrap();
        for row in [0usize, 1, 685, N_SAMPLES - 1] {
            assert_eq!(
                column[row],
                features[[row, col]],
                "column {name} disagrees with matrix column {col} at row {row}"
            );
        }
    }

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_banknote_authentication_no_need_download() {
    let download_dir = "./test_banknote_authentication_no_need_download";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();

    // This downloads the ZIP file, extracts it, and copies the single data file to
    // the name the loader expects.
    {
        let temp_dir_path = download_dir_path.join("temp");
        create_dir_all(&temp_dir_path).unwrap();
        download_to(
            BANKNOTE_AUTHENTICATION_URL,
            &temp_dir_path,
            Some("banknote_authentication.zip"),
        )
        .unwrap();
        unzip(
            &temp_dir_path.join("banknote_authentication.zip"),
            &temp_dir_path,
        )
        .unwrap();
        copy(
            temp_dir_path.join("data_banknote_authentication.txt"),
            download_dir_path.join("banknote_authentication.csv"),
        )
        .unwrap();
        remove_dir_all(&temp_dir_path).unwrap();
    }

    // The loader uses the cached file.
    let dataset = BanknoteAuthentication::new(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_SAMPLES);

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_banknote_authentication_overwrite() {
    let download_dir = "./test_banknote_authentication_overwrite";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();
    {
        let path = download_dir_path.join("banknote_authentication.csv");
        let mut fake = File::create(path).unwrap();
        fake.write_all(b"fake data").unwrap();
    }

    // The loader replaces the corrupt cached file with the dataset.
    let dataset = BanknoteAuthentication::new(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_SAMPLES);

    assert!(
        file_sha256_matches(
            &download_dir_path.join("banknote_authentication.csv"),
            BANKNOTE_AUTHENTICATION_SHA256
        )
        .unwrap()
    );

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_banknote_authentication_into_data() {
    let download_dir = "./test_banknote_authentication_into_data";

    let dataset = BanknoteAuthentication::new(download_dir);
    let mut table = dataset.into_data().unwrap();
    // `into_data` consumes the dataset and returns the owned table.

    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), 5);

    // Owned labels are correct: one of the 2 known class codes.
    for (i, &label) in table
        .column("class")
        .unwrap()
        .as_integer()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert!(
            label == 0 || label == 1,
            "labels[{}] = {} is not a known class",
            i,
            label
        );
    }

    // The caller can edit the owned table directly.
    if let Some(ColumnData::Numeric(values)) = table.column_mut("variance").map(|c| c.data_mut()) {
        values[0] = 0.5;
    }
    assert_eq!(
        table.column("variance").unwrap().as_numeric().unwrap()[0],
        0.5
    );

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_banknote_authentication_take_data() {
    let download_dir = "./test_banknote_authentication_take_data";

    let mut dataset = BanknoteAuthentication::new(download_dir);
    let table = dataset.take_data().unwrap();

    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), 5);

    // `take_data` clears the in-memory table. The next load reads the cached file.
    let reloaded = dataset.data().unwrap();
    assert_eq!(reloaded.n_samples(), N_SAMPLES);
    assert_eq!(reloaded.n_columns(), 5);

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_banknote_authentication_get_data() {
    let download_dir = "./test_banknote_authentication_get_data";

    let dataset = BanknoteAuthentication::new(download_dir);
    // Before a load, `get_data` returns `None` without a download.
    assert!(dataset.get_data().is_none());

    // After a load, `get_data` returns a reference to the cached table.
    dataset.data().unwrap();
    let table = dataset.get_data().unwrap();
    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_eq!(table.n_columns(), 5);

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_banknote_authentication_get_data_mut() {
    let download_dir = "./test_banknote_authentication_get_data_mut";

    let mut dataset = BanknoteAuthentication::new(download_dir);
    // Before a load, `get_data_mut` returns `None` without a download.
    assert!(dataset.get_data_mut().is_none());

    // This loads the dataset, then mutates the cached table in place. No clone
    // or reload occurs.
    dataset.data().unwrap();
    if let Some(table) = dataset.get_data_mut()
        && let Some(ColumnData::Numeric(values)) =
            table.column_mut("variance").map(|c| c.data_mut())
    {
        values[0] = 0.25;
    }

    // The cached table keeps the edit.
    let table = dataset.data().unwrap();
    assert_eq!(
        table.column("variance").unwrap().as_numeric().unwrap()[0],
        0.25
    );

    remove_dir_all(download_dir).unwrap();
}
