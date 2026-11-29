//! Integration tests for the Fashion-MNIST dataset loader.
//!
//! The tests check the loaded data, cache reuse, and replacement of corrupt files.
//! They also check the image layout and the train, test, and combined subsets.
//! The cache tests cover both shared and mutable access to the loaded table.

#![cfg(feature = "dataset")]

/// Shares file checksum checks across the loader tests.
mod common;

use common::file_sha256_matches;
use dataset_ml::Mnist;
use dataset_ml::dataset::fashion_mnist::FashionMnist;
use dataset_ml::table::{ColumnData, Table};
use ndarray::{Array1, Array2};
use std::fs::{File, create_dir_all, remove_dir_all};
use std::io::Write;
use std::path::Path;

/// SHA-256 of the cached (decompressed) test-partition image file.
const TEST_IMAGES_SHA256: &str = "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b";

/// Cache filename of the decompressed test-partition image file.
const TEST_IMAGES_FILENAME: &str = "fashion-t10k-images-idx3-ubyte";

/// Cache filename of the decompressed test-partition label file.
const TEST_LABELS_FILENAME: &str = "fashion-t10k-labels-idx1-ubyte";

/// Number of images in the training partition.
const N_TRAIN: usize = 60_000;

/// Number of images in the test partition.
const N_TEST: usize = 10_000;

/// Number of images in both partitions together.
const N_ALL: usize = 70_000;

/// Number of pixels per image (28 x 28).
const N_PIXELS: usize = 784;

/// The 2 column names, in source order.
const COLUMN_NAMES: [&str; 2] = ["pixels", "class"];

/// Images per class in the training partition. The source balances the classes
/// exactly.
const N_TRAIN_PER_CLASS: usize = 6_000;

/// Images per class in the test partition.
const N_TEST_PER_CLASS: usize = 1_000;

/// Sum of every pixel of the training partition.
const TRAIN_PIXEL_SUM: u64 = 3_431_114_169;

/// Sum of every pixel of the test partition.
const TEST_PIXEL_SUM: u64 = 573_469_082;

/// Borrow the `pixels` column of the table.
fn pixels_of(table: &Table) -> &Array2<u8> {
    table.column("pixels").unwrap().as_bytes().unwrap()
}

/// Borrow the `class` column of the table.
fn classes_of(table: &Table) -> &Array1<i64> {
    table.column("class").unwrap().as_integer().unwrap()
}

/// Count the images of each garment class.
fn class_counts(classes: &Array1<i64>) -> [usize; 10] {
    let mut counts = [0usize; 10];
    for &class in classes.iter() {
        counts[class as usize] += 1;
    }
    counts
}

/// Sum every pixel of the image matrix.
fn pixel_sum(pixels: &Array2<u8>) -> u64 {
    pixels.iter().map(|&pixel| u64::from(pixel)).sum()
}

/// Check the column names, types, and loader constants.
fn assert_fashion_columns(table: &Table) {
    assert_eq!(table.n_columns(), 2);
    assert_eq!(table.names().collect::<Vec<_>>(), COLUMN_NAMES);

    assert_eq!(FashionMnist::FEATURE_NAMES, ["pixels"]);
    assert_eq!(FashionMnist::TARGET, "class");

    let pixels = table.column(FashionMnist::FEATURE_NAMES[0]).unwrap();
    assert!(
        matches!(pixels.data(), ColumnData::Bytes(_)),
        "pixels should be a bytes column"
    );

    let class = table.column(FashionMnist::TARGET).unwrap();
    assert!(
        matches!(class.data(), ColumnData::Integer(_)),
        "class should be an integer column"
    );
}

/// Assert the invariants that hold for every Fashion-MNIST subset: the shapes
/// and the label domain.
fn assert_fashion_shape(table: &Table, n_samples: usize) {
    assert_fashion_columns(table);
    assert_eq!(table.n_samples(), n_samples);

    let pixels = pixels_of(table);
    let classes = classes_of(table);
    assert_eq!(pixels.shape(), &[n_samples, N_PIXELS]);
    assert_eq!(classes.len(), n_samples);

    for (row, &class) in classes.iter().enumerate() {
        assert!(
            (0..FashionMnist::CLASS_NAMES.len() as i64).contains(&class),
            "class[{}] = {} names no class",
            row,
            class
        );
    }
}

#[test]
// Verifies that CLASS_NAMES names the 10 garment classes in the source's order.
fn test_fashion_mnist_class_names() {
    assert_eq!(FashionMnist::CLASS_NAMES.len(), 10);
    assert_eq!(
        FashionMnist::CLASS_NAMES,
        [
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot",
        ]
    );
}

#[test]
// Verifies that the Fashion-MNIST training partition loads with the correct
// column layout, shapes, exact class balance, and pinned pixel values.
fn test_load_fashion_mnist() {
    let download_dir = "./test_load_fashion_mnist"; // The loader creates the directory if necessary.

    let dataset = FashionMnist::new(download_dir);
    let table = dataset.data().unwrap();

    assert_fashion_shape(table, N_TRAIN);

    let pixels = pixels_of(table);
    let classes = classes_of(table);

    assert_eq!(
        class_counts(classes),
        [N_TRAIN_PER_CLASS; 10],
        "the training partition should hold exactly 6,000 images per class"
    );
    assert_eq!(
        pixel_sum(pixels),
        TRAIN_PIXEL_SUM,
        "the training pixel sum should match"
    );

    // The partition keeps its source order: the first image is an ankle boot and
    // the last a sandal.
    assert_eq!(classes[0], 9);
    assert_eq!(FashionMnist::CLASS_NAMES[classes[0] as usize], "Ankle boot");
    assert_eq!(classes[N_TRAIN - 1], 5);

    // The first image, pinned. It holds 433 inked pixels that sum to 76,247, and
    // its first inked pixel is at flat index 96.
    let first = pixels.row(0);
    assert_eq!(first.iter().filter(|&&pixel| pixel != 0).count(), 433);
    assert_eq!(first.iter().map(|&p| u64::from(p)).sum::<u64>(), 76_247);
    assert_eq!(
        first.iter().position(|&pixel| pixel != 0),
        Some(96),
        "the first inked pixel should be at flat index 96"
    );
    assert_eq!(first[96], 1);

    // Pixels use the full 0..=255 range.
    assert_eq!(*pixels.iter().min().unwrap(), 0);
    assert_eq!(*pixels.iter().max().unwrap(), 255);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Checks that the 28 x 28 image view and the flat pixel rows match. The numeric feature matrix
// stores the same values as `f64`.
fn test_fashion_mnist_images_view() {
    let download_dir = "./test_fashion_mnist_images_view";

    let dataset = FashionMnist::new_test(download_dir);
    let table = dataset.data().unwrap();
    let pixels = pixels_of(table);

    let images = pixels
        .view()
        .into_shape_with_order((N_TEST, 28, 28))
        .unwrap();
    assert_eq!(images.shape(), &[N_TEST, 28, 28]);

    // The view indexes the same bytes as the flat matrix: `[image, row, col]`
    // maps to flat index `row * 28 + col`.
    for image in [0usize, 1, N_TEST - 1] {
        for row in [0usize, 5, 14, 27] {
            for col in [0usize, 12, 27] {
                assert_eq!(
                    images[[image, row, col]],
                    pixels[[image, row * 28 + col]],
                    "image {} pixel ({}, {}) disagrees between the two shapes",
                    image,
                    row,
                    col
                );
            }
        }
    }

    // The bytes column contributes its full width to the feature matrix.
    let features = table.numeric_matrix(&FashionMnist::FEATURE_NAMES).unwrap();
    assert_eq!(features.shape(), &[N_TEST, N_PIXELS]);
    for image in [0usize, 1, N_TEST - 1] {
        for col in [0usize, 96, N_PIXELS - 1] {
            assert_eq!(features[[image, col]], f64::from(pixels[[image, col]]));
        }
    }

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that new_test() loads the 10,000-image test partition.
fn test_fashion_mnist_test_subset() {
    let download_dir = "./test_fashion_mnist_test_subset";

    let dataset = FashionMnist::new_test(download_dir);
    let table = dataset.data().unwrap();

    assert_fashion_shape(table, N_TEST);

    let pixels = pixels_of(table);
    let classes = classes_of(table);

    assert_eq!(
        class_counts(classes),
        [N_TEST_PER_CLASS; 10],
        "the test partition should hold exactly 1,000 images per class"
    );
    assert_eq!(
        pixel_sum(pixels),
        TEST_PIXEL_SUM,
        "the test pixel sum should match"
    );

    assert_eq!(classes[0], 9);
    assert_eq!(classes[N_TEST - 1], 5);

    // The first image, pinned.
    let first = pixels.row(0);
    assert_eq!(first.iter().filter(|&&pixel| pixel != 0).count(), 267);
    assert_eq!(first.iter().map(|&p| u64::from(p)).sum::<u64>(), 33_456);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that new_all() concatenates the training partition and then the test
// partition, in that order.
fn test_fashion_mnist_all_subset() {
    let download_dir = "./test_fashion_mnist_all_subset";

    let dataset = FashionMnist::new_all(download_dir);
    let table = dataset.data().unwrap();

    assert_fashion_shape(table, N_ALL);

    let pixels = pixels_of(table);
    let classes = classes_of(table);

    // Train comes first, then test. The boundary sits at index 60,000.
    assert_eq!(classes[N_TRAIN - 1], 5);
    assert_eq!(classes[N_TRAIN], 9);
    assert_eq!(classes[N_ALL - 1], 5);

    // Both partitions are exactly balanced, so their sum is too.
    assert_eq!(
        class_counts(classes),
        [N_TRAIN_PER_CLASS + N_TEST_PER_CLASS; 10]
    );
    assert_eq!(pixel_sum(pixels), TRAIN_PIXEL_SUM + TEST_PIXEL_SUM);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that Fashion-MNIST and MNIST can share one storage directory. Their
// upstream files carry the same names, so this loader prefixes its cached names
// with `fashion-`.
fn test_fashion_mnist_shares_dir_with_mnist() {
    let download_dir = "./test_fashion_mnist_shares_dir_with_mnist";
    let download_dir_path = Path::new(download_dir);

    let fashion = FashionMnist::new_test(download_dir);
    let fashion_table = fashion.data().unwrap();

    let mnist = Mnist::new_test(download_dir);
    let mnist_table = mnist.data().unwrap();

    // Both cache files sit in the one directory, under different names.
    assert!(download_dir_path.join(TEST_IMAGES_FILENAME).exists());
    assert!(download_dir_path.join("t10k-images-idx3-ubyte").exists());

    // Neither load overwrote the other: the 2 datasets hold different bytes.
    let mnist_pixels = mnist_table.column("pixels").unwrap().as_bytes().unwrap();
    assert_eq!(pixel_sum(pixels_of(fashion_table)), TEST_PIXEL_SUM);
    assert_ne!(pixel_sum(mnist_pixels), TEST_PIXEL_SUM);
    assert_eq!(classes_of(fashion_table)[0], 9);
    assert_eq!(
        mnist_table.column("digit").unwrap().as_integer().unwrap()[0],
        7
    );

    // A reload of the first dataset still reads its own cached file.
    let fashion_again = FashionMnist::new_test(download_dir);
    assert_eq!(
        pixel_sum(pixels_of(fashion_again.data().unwrap())),
        TEST_PIXEL_SUM
    );

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that Fashion-MNIST reuses a cached file instead of a new download.
fn test_fashion_mnist_no_need_download() {
    let download_dir = "./test_fashion_mnist_no_need_download";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();

    // The first loader caches the file. The second loader uses the cached file.
    FashionMnist::new_test(download_dir).data().unwrap();
    assert!(
        file_sha256_matches(
            &download_dir_path.join(TEST_IMAGES_FILENAME),
            TEST_IMAGES_SHA256
        )
        .unwrap(),
        "the cached image file should match the expected SHA256"
    );

    let dataset = FashionMnist::new_test(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_TEST);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that the loader detects a corrupt or fake IDX file and overwrites it
// with the real one.
fn test_fashion_mnist_overwrite() {
    let download_dir = "./test_fashion_mnist_overwrite";
    let download_dir_path = Path::new(download_dir);
    create_dir_all(download_dir_path).unwrap();
    {
        // A short fake file cannot even hold an IDX header. The SHA-256 check must reject it
        // before the parser reads it.
        let mut fake_images = File::create(download_dir_path.join(TEST_IMAGES_FILENAME)).unwrap();
        fake_images.write_all(b"fake data").unwrap();
        let mut fake_labels = File::create(download_dir_path.join(TEST_LABELS_FILENAME)).unwrap();
        fake_labels.write_all(b"fake data").unwrap();
    }

    let dataset = FashionMnist::new_test(download_dir);
    assert_eq!(dataset.data().unwrap().n_samples(), N_TEST);

    assert!(
        file_sha256_matches(
            &download_dir_path.join(TEST_IMAGES_FILENAME),
            TEST_IMAGES_SHA256
        )
        .unwrap()
    );

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that into_data() returns the owned table and consumes the dataset.
fn test_fashion_mnist_into_data() {
    let download_dir = "./test_fashion_mnist_into_data";

    let dataset = FashionMnist::new_test(download_dir);
    let mut table = dataset.into_data().unwrap();
    // `into_data` consumes the dataset and returns the owned table.

    assert_fashion_columns(&table);
    assert_eq!(table.n_samples(), N_TEST);
    assert_eq!(pixels_of(&table).shape(), &[N_TEST, N_PIXELS]);
    assert_eq!(classes_of(&table).len(), N_TEST);

    // The caller can edit the owned table directly.
    if let Some(ColumnData::Bytes(values)) = table.column_mut("pixels").map(|c| c.data_mut()) {
        values[[0, 0]] = 255;
    }
    assert_eq!(pixels_of(&table)[[0, 0]], 255);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that take_data() returns the owned table and leaves the instance reusable.
fn test_fashion_mnist_take_data() {
    let download_dir = "./test_fashion_mnist_take_data";

    let mut dataset = FashionMnist::new_test(download_dir);
    let table = dataset.take_data().unwrap();

    assert_eq!(pixels_of(&table).shape(), &[N_TEST, N_PIXELS]);
    assert_eq!(classes_of(&table).len(), N_TEST);

    // `take_data` clears the in-memory table. The next load uses the cached files.
    let table = dataset.data().unwrap();
    assert_eq!(pixels_of(table).shape(), &[N_TEST, N_PIXELS]);
    assert_eq!(classes_of(table).len(), N_TEST);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Checks that `get_data` returns a cached reference only after a load.
fn test_fashion_mnist_get_data() {
    let download_dir = "./test_fashion_mnist_get_data";

    let dataset = FashionMnist::new_test(download_dir);
    // Before a load, `get_data` returns `None` without a download.
    assert!(dataset.get_data().is_none());

    dataset.data().unwrap();
    let table = dataset.get_data().unwrap();
    assert_eq!(pixels_of(table).shape(), &[N_TEST, N_PIXELS]);
    assert_eq!(classes_of(table).len(), N_TEST);

    remove_dir_all(download_dir).unwrap();
}

#[test]
// Verifies that get_data_mut() edits the cached table in place.
fn test_fashion_mnist_get_data_mut() {
    let download_dir = "./test_fashion_mnist_get_data_mut";

    let mut dataset = FashionMnist::new_test(download_dir);
    // Before a load, `get_data_mut` returns `None` without a download.
    assert!(dataset.get_data_mut().is_none());

    // `get_data_mut` binarizes the first image in place.
    dataset.data().unwrap();
    if let Some(table) = dataset.get_data_mut()
        && let Some(ColumnData::Bytes(values)) = table.column_mut("pixels").map(|c| c.data_mut())
    {
        for col in 0..N_PIXELS {
            values[[0, col]] = u8::from(values[[0, col]] > 127);
        }
    }

    // The cached table keeps the edit.
    let pixels = pixels_of(dataset.data().unwrap());
    assert!(
        pixels.row(0).iter().all(|&pixel| pixel <= 1),
        "the first image should hold only 0 and 1 after binarization"
    );
    assert!(
        pixels.row(1).iter().any(|&pixel| pixel > 1),
        "the second image should stay untouched"
    );

    remove_dir_all(download_dir).unwrap();
}
