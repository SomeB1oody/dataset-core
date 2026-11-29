//! Integration tests for the SMS Spam dataset loader.
//!
//! The tests check the loaded data, cache reuse, and replacement of corrupt files.
//! The cache tests cover both shared and mutable access to the loaded table.

#![cfg(feature = "dataset")]

/// Shares file checksum checks across the loader tests.
mod common;

use common::file_sha256_matches;
use dataset_ml::dataset::sms_spam::*;
use dataset_ml::table::{ColumnData, Table};
use std::fs::{File, create_dir_all, remove_dir_all};
use std::io::Write;
use std::path::Path;

/// SHA-256 of the cached SMS Spam dataset file (`sms_spam.csv`).
const SMS_SPAM_SHA256: &str = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d";

/// The SMS Spam dataset has this many samples.
const N_SAMPLES: usize = 5_574;

/// The 2 column names, in source order.
const COLUMN_NAMES: [&str; 2] = ["text", "label"];

/// Check the column layout for 2 columns, 1 text feature and 1 string target.
fn assert_sms_spam_schema(table: &Table) {
    // Every name in the loader's constants reaches a real column.
    for name in SmsSpam::FEATURE_NAMES {
        assert!(
            table.column(name).is_some(),
            "FEATURE_NAMES entry `{name}` names no column"
        );
    }
    assert!(
        table.column(SmsSpam::TARGET).is_some(),
        "TARGET `{}` names no column",
        SmsSpam::TARGET
    );
    assert!(
        !SmsSpam::FEATURE_NAMES.contains(&SmsSpam::TARGET),
        "the target must not also be a feature"
    );
    assert_eq!(table.n_columns(), 2);
    assert_eq!(table.names().collect::<Vec<_>>(), COLUMN_NAMES);

    assert_eq!(SmsSpam::FEATURE_NAMES, ["text"]);
    assert_eq!(SmsSpam::TARGET, "label");

    let text = table.column(SmsSpam::FEATURE_NAMES[0]).unwrap();
    assert!(matches!(text.data(), ColumnData::String(_)));

    let label = table.column(SmsSpam::TARGET).unwrap();
    assert!(matches!(label.data(), ColumnData::String(_)));
}

/// Check the column layout, sample count, and counts of the 2 labels. Each message must contain
/// text.
fn assert_sms_spam_semantics(table: &Table) {
    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_sms_spam_schema(table);

    let texts = table
        .column(SmsSpam::FEATURE_NAMES[0])
        .unwrap()
        .as_string()
        .unwrap();
    let labels = table.column(SmsSpam::TARGET).unwrap().as_string().unwrap();
    assert_eq!(texts.len(), N_SAMPLES);
    assert_eq!(labels.len(), N_SAMPLES);

    let mut ham = 0usize;
    let mut spam = 0usize;
    for (i, label) in labels.iter().enumerate() {
        match label.as_str() {
            "ham" => ham += 1,
            "spam" => spam += 1,
            other => panic!("labels[{i}] = {other:?} is not `ham` or `spam`"),
        }
    }
    assert_eq!(ham, 4827, "expected 4,827 ham messages");
    assert_eq!(spam, 747, "expected 747 spam messages");

    for (i, text) in texts.iter().enumerate() {
        assert!(!text.is_empty(), "texts[{i}] should not be empty");
    }

    // The first record is a known ham message (the dataset ordering is fixed by
    // the pinned SHA-256).
    assert_eq!(labels[0], "ham");
    assert!(
        texts[0].starts_with("Go until jurong point"),
        "texts[0] = {:?} does not match the known first message",
        texts[0]
    );
}

#[test]
fn test_load_sms_spam() {
    let download_dir = "./test_load_sms_spam"; // The loader creates the directory if necessary.

    let dataset = SmsSpam::new(download_dir);
    assert_sms_spam_semantics(dataset.data().unwrap());

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_sms_spam_no_need_download() {
    let download_dir = "./test_sms_spam_no_need_download";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();

    // The first load downloads and extracts the ZIP file into the cache.
    // The second instance then reuses the extracted file.
    SmsSpam::new(download_dir).data().unwrap();
    assert!(
        file_sha256_matches(&download_dir_path.join("sms_spam.csv"), SMS_SPAM_SHA256).unwrap(),
        "cached sms_spam.csv should match the expected SHA256"
    );

    let dataset = SmsSpam::new(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_SAMPLES);

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_sms_spam_overwrite() {
    let download_dir = "./test_sms_spam_overwrite";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();
    {
        let path = download_dir_path.join("sms_spam.csv");
        let mut fake = File::create(path).unwrap();
        fake.write_all(b"fake data").unwrap();
    }

    let dataset = SmsSpam::new(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_SAMPLES);

    assert!(file_sha256_matches(&download_dir_path.join("sms_spam.csv"), SMS_SPAM_SHA256).unwrap());

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_sms_spam_into_data() {
    let download_dir = "./test_sms_spam_into_data";

    let dataset = SmsSpam::new(download_dir);
    let mut table = dataset.into_data().unwrap();
    // `into_data()` consumes `dataset`. The table is fully owned.

    assert_eq!(table.n_samples(), N_SAMPLES);
    assert_sms_spam_schema(&table);

    // The caller can edit the owned table directly.
    if let Some(ColumnData::String(values)) = table.column_mut("text").map(|c| c.data_mut()) {
        values[0] = "cleaned text".to_string();
    }
    assert_eq!(
        table.column("text").unwrap().as_string().unwrap()[0],
        "cleaned text"
    );

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_sms_spam_take_data() {
    let download_dir = "./test_sms_spam_take_data";

    let mut dataset = SmsSpam::new(download_dir);
    let table = dataset.take_data().unwrap();
    assert_eq!(table.n_samples(), N_SAMPLES);

    // `take_data` clears the in-memory table. The next load reads the cached file.
    assert_eq!(dataset.data().unwrap().n_samples(), N_SAMPLES);

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_sms_spam_get_data() {
    let download_dir = "./test_sms_spam_get_data";

    let dataset = SmsSpam::new(download_dir);
    // Before a load, `get_data` returns `None` without a download.
    assert!(dataset.get_data().is_none());

    // This loads the dataset. get_data() then returns the cached reference.
    dataset.data().unwrap();
    assert_eq!(dataset.get_data().unwrap().n_samples(), N_SAMPLES);

    remove_dir_all(download_dir).unwrap();
}

#[test]
fn test_sms_spam_get_data_mut() {
    let download_dir = "./test_sms_spam_get_data_mut";

    let mut dataset = SmsSpam::new(download_dir);
    // Before a load, `get_data_mut` returns `None` without a download.
    assert!(dataset.get_data_mut().is_none());

    // This loads the dataset. It then mutates the cached text column in place,
    // with no clone and no reload.
    dataset.data().unwrap();
    if let Some(table) = dataset.get_data_mut()
        && let Some(ColumnData::String(values)) = table.column_mut("text").map(|c| c.data_mut())
    {
        values[0] = "normalized".to_string();
    }

    // The cached table keeps the edit.
    let table = dataset.data().unwrap();
    assert_eq!(
        table.column("text").unwrap().as_string().unwrap()[0],
        "normalized"
    );
    assert_eq!(
        table.column("label").unwrap().as_string().unwrap()[0],
        "ham",
        "the other columns should stay untouched"
    );

    remove_dir_all(download_dir).unwrap();
}
