//! MNIST database of handwritten digits.
//!
//! The dataset has 70,000 grayscale images of handwritten digits. Each image is 28 x 28 pixels.
//! The training partition has 60,000 images. The test partition has 10,000 images.
//! Each label gives the digit from 0 to 9.
//!
//! **Columns (2):**
//!
//! | Name     | Type      | Description                                                                        |
//! |----------|-----------|------------------------------------------------------------------------------------|
//! | `pixels` | `Bytes`   | 784 pixel intensities per image, one 28 x 28 image flattened in row-major order, each value in `0..=255` |
//! | `digit`  | `Integer` | the digit the image shows, one of `0`-`9`                                          |
//!
//! The source designates `pixels` as the input ([`Mnist::FEATURE_NAMES`](crate::Mnist::FEATURE_NAMES)) and
//! `digit` as the label ([`Mnist::TARGET`](crate::Mnist::TARGET)).
//!
//! **Samples:**
//! - Training partition: 60,000
//! - Test partition: 10,000
//! - Both: 70,000
//!
//! **Application:** Multi-class image classification / handwritten digit recognition
//!
//! **Missing values:** none.
//!
//! The source has 4 gzip-compressed IDX files. Each partition needs an image file and a label file.
//! IDX stores big-endian 4-byte header values before the raw bytes.
//! The loader caches the decompressed files under their source names.
//!
//! **Source:** LeCun, Y., Cortes, C., and Burges, C. J. C. The MNIST database of
//! handwritten digits. This loader reads the 4 canonical IDX files from the
//! `ossci-datasets` mirror. <http://yann.lecun.com/exdb/mnist/>

use super::idx::{self, Partition};
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError};

/// The name of the dataset.
const MNIST_DATASET_NAME: &str = "mnist";

/// Number of samples in the training partition.
const N_TRAIN_SAMPLES: usize = 60_000;

/// Number of samples in the test partition.
const N_TEST_SAMPLES: usize = 10_000;

/// The training partition: 60,000 images.
static TRAIN_PARTITION: Partition = Partition {
    images_url: "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    images_filename: "train-images-idx3-ubyte",
    images_sha256: "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    labels_url: "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    labels_filename: "train-labels-idx1-ubyte",
    labels_sha256: "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    n_samples: N_TRAIN_SAMPLES,
};

/// The test partition: 10,000 images.
static TEST_PARTITION: Partition = Partition {
    images_url: "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    images_filename: "t10k-images-idx3-ubyte",
    images_sha256: "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    labels_url: "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
    labels_filename: "t10k-labels-idx1-ubyte",
    labels_sha256: "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
    n_samples: N_TEST_SAMPLES,
};

/// Subset selector: the training partition (60,000 images).
const SUBSET_TRAIN: &[&Partition] = &[&TRAIN_PARTITION];

/// Subset selector: the test partition (10,000 images).
const SUBSET_TEST: &[&Partition] = &[&TEST_PARTITION];

/// Subset selector: both partitions (70,000 images, train followed by test).
const SUBSET_ALL: &[&Partition] = &[&TRAIN_PARTITION, &TEST_PARTITION];

/// Loader for the MNIST dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::mnist)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// MNIST holds 70,000 grayscale images of handwritten digits. Each image has 28 x 28 pixels. The
/// source combines 2 NIST databases. The training and test partitions use different groups of
/// writers. The task is to recognize the digit in each image.
///
/// ## Columns
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `pixels` | `Bytes` | 784 intensities in row-major order, each in `0..=255` |
/// | `digit` | `Integer` | the digit the image shows, `0`-`9` |
///
/// [`Mnist::FEATURE_NAMES`] names `pixels`. [`Mnist::TARGET`] names `digit`.
/// Each image takes 1 row of 784 bytes. Pixel value 0 represents the background, and 255 is the
/// darkest ink.
/// Reshape a view of a row to `(28, 28)` to read the image without copying the pixels.
/// The dataset has no missing values.
///
/// ## Subsets
///
/// - [`Mnist::new`] selects the 60,000 training images.
/// - [`Mnist::new_test`] selects the 10,000 test images.
/// - [`Mnist::new_all`] selects all 70,000 images, with training images first.
///
/// Train on the training partition and report results on the test partition to compare with
/// published results.
/// Training counts range from 5,421 images of `5` to 6,742 images of `1`.
///
/// ## Source Format
///
/// Each partition has 1 gzip-compressed IDX image file and 1 gzip-compressed IDX label file.
/// Each IDX file starts with a header of big-endian 4-byte integers, followed by the raw bytes.
/// The loader decompresses only the files for the selected subset and caches them under their
/// source names.
/// See the [MNIST database](http://yann.lecun.com/exdb/mnist/).
///
/// ## Citation
///
/// Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner (1998). "Gradient-based learning applied to
/// document recognition."
/// *Proceedings of the IEEE*, 86(11), 2278-2324. <https://doi.org/10.1109/5.726791>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Mnist;
///
/// let download_dir = "./mnist";
///
/// let mut dataset = Mnist::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 60000);
/// assert_eq!(table.n_columns(), 2);
///
/// let pixels = table.column("pixels").unwrap().as_bytes().unwrap();
/// assert_eq!(pixels.shape(), &[60000, 784]);
///
/// let images = pixels.view().into_shape_with_order((60000, 28, 28)).unwrap();
/// assert_eq!(images.shape(), &[60000, 28, 28]);
///
/// let features = table.numeric_matrix(&Mnist::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[60000, 784]);
///
/// let scaled = features.mapv(|pixel| pixel / 255.0);
/// assert_eq!(scaled.shape(), &[60000, 784]);
///
/// let digits = table.column(Mnist::TARGET).unwrap().as_integer().unwrap();
/// assert_eq!(digits.len(), 60000);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("pixels") {
///         if let dataset_ml::ColumnData::Bytes(values) = column.data_mut() {
///             values[[0, 0]] = 255;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 60000);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 60000);
/// ```
#[derive(Debug)]
pub struct Mnist {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Mnist {
    /// The column the source designates as the model input.
    pub const FEATURE_NAMES: [&'static str; 1] = ["pixels"];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "digit";

    /// Create a loader for the 60,000 training images.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - A loader with an empty cache.
    pub fn new(storage_dir: &str) -> Self {
        Self::with_subset(storage_dir, SUBSET_TRAIN)
    }

    /// Create a loader for the 10,000 test images.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - A loader with an empty cache.
    pub fn new_test(storage_dir: &str) -> Self {
        Self::with_subset(storage_dir, SUBSET_TEST)
    }

    /// Create a loader for the 70,000 images.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - A loader with an empty cache.
    ///
    /// # Notes
    ///
    /// The loader puts the training records before the test records.
    pub fn new_all(storage_dir: &str) -> Self {
        Self::with_subset(storage_dir, SUBSET_ALL)
    }

    /// Construct an instance whose loader reads the given partitions.
    fn with_subset(storage_dir: &str, subset: &'static [&'static Partition]) -> Self {
        Mnist {
            dataset: Dataset::new(storage_dir, move |dir| Self::load_data(dir, subset)),
        }
    }

    /// Get and parse the MNIST dataset for the requested subset.
    fn load_data(dir: &str, subset: &'static [&'static Partition]) -> Result<Table, DatasetError> {
        let (pixels, labels) = idx::load_partitions(dir, MNIST_DATASET_NAME, subset)?;

        Table::new(
            MNIST_DATASET_NAME,
            vec![
                Column::new(Self::FEATURE_NAMES[0], ColumnData::Bytes(pixels)),
                Column::new(Self::TARGET, ColumnData::Integer(labels.mapv(i64::from))),
            ],
        )
    }

    /// Get the parsed table.
    ///
    /// # Returns
    ///
    /// - `&Table` - Reference to the cached table.
    ///
    /// # Notes
    ///
    /// This method loads the table if the cache is empty.
    ///
    /// # Errors
    ///
    /// Returns `DatasetError` if file access, a download, a hash check, or parsing fails.
    /// The method also returns this error if decompression fails.
    pub fn data(&self) -> Result<&Table, DatasetError> {
        self.dataset.load()
    }

    /// Get a reference to the cached table without loading data.
    ///
    /// # Returns
    ///
    /// - `Option<&Table>` - Reference to the cached table, or `None` if the cache is empty.
    pub fn get_data(&self) -> Option<&Table> {
        self.dataset.get()
    }

    /// Get a mutable reference to the cached table without loading data.
    ///
    /// # Returns
    ///
    /// - `Option<&mut Table>` - Mutable reference to the cached table, or `None` if the cache is empty.
    ///
    /// # Notes
    ///
    /// Edits stay in the cache.
    pub fn get_data_mut(&mut self) -> Option<&mut Table> {
        self.dataset.get_mut()
    }

    /// Load the table if necessary, then consume the loader and return the table.
    ///
    /// # Returns
    ///
    /// - `Table` - Owned table.
    ///
    /// # Notes
    ///
    /// This method moves the table without copying it.
    ///
    /// # Panics
    ///
    /// Panics if the cache is empty after a successful load.
    ///
    /// # Errors
    ///
    /// Returns `DatasetError` if file access, a download, a hash check, or parsing fails.
    /// The method also returns this error if decompression fails.
    pub fn into_data(self) -> Result<Table, DatasetError> {
        self.dataset.load()?;
        Ok(self
            .dataset
            .into_inner()
            .expect("data is present after a successful load"))
    }

    /// Load the table if necessary, then move it out of the cache.
    ///
    /// # Returns
    ///
    /// - `Table` - Owned table.
    ///
    /// # Notes
    ///
    /// A later call to a loading method runs the loader again.
    ///
    /// # Panics
    ///
    /// Panics if the cache is empty after a successful load.
    ///
    /// # Errors
    ///
    /// Returns `DatasetError` if file access, a download, a hash check, or parsing fails.
    /// The method also returns this error if decompression fails.
    pub fn take_data(&mut self) -> Result<Table, DatasetError> {
        self.dataset.load()?;
        Ok(self
            .dataset
            .take()
            .expect("data is present after a successful load"))
    }
}

impl_ml_dataset!(Mnist, "mnist");
