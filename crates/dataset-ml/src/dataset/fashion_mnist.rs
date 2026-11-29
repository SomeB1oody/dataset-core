//! Fashion-MNIST dataset of clothing images.
//!
//! The dataset has 70,000 grayscale clothing images. Each image is 28 x 28 pixels.
//! The training partition has 60,000 images. The test partition has 10,000 images.
//! Each label identifies 1 of 10 garment classes.
//!
//! Fashion-MNIST matches [`crate::dataset::mnist`] in image size, class
//! count, partition sizes, and file format. Its classes overlap more, so it is
//! the harder task of the 2.
//!
//! **Columns (2):**
//!
//! | Name     | Type      | Description                                                                        |
//! |----------|-----------|------------------------------------------------------------------------------------|
//! | `pixels` | `Bytes`   | 784 pixel intensities per image, one 28 x 28 image flattened in row-major order, each value in `0..=255` |
//! | `class`  | `Integer` | the garment class, one of `0`-`9`                                                  |
//!
//! The source designates `pixels` as the input
//! ([`FashionMnist::FEATURE_NAMES`](crate::FashionMnist::FEATURE_NAMES)) and `class` as the label
//! ([`FashionMnist::TARGET`](crate::FashionMnist::TARGET)). See
//! [`FashionMnist::CLASS_NAMES`](crate::FashionMnist::CLASS_NAMES) for the
//! name of each class code.
//!
//! **Samples:**
//! - Training partition: 60,000 (exactly 6,000 per class)
//! - Test partition: 10,000 (exactly 1,000 per class)
//! - Both: 70,000
//!
//! **Application:** Multi-class image classification / garment recognition
//!
//! **Missing values:** none.
//!
//! The loader reads 2 gzip-compressed IDX files per partition.
//! It caches the decompressed files with a `fashion-` prefix.
//! Fashion-MNIST and MNIST can share a storage directory.
//!
//! **Source:** Xiao, H., Rasul, K., and Vollgraf, R. (2017). Fashion-MNIST.
//! Zalando Research, released under the MIT license.
//! <https://github.com/zalandoresearch/fashion-mnist>

use super::idx::{self, N_CLASSES, Partition};
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError};

/// The name of the dataset.
const FASHION_MNIST_DATASET_NAME: &str = "fashion_mnist";

/// Number of samples in the training partition.
const N_TRAIN_SAMPLES: usize = 60_000;

/// Number of samples in the test partition.
const N_TEST_SAMPLES: usize = 10_000;

/// The training partition: 60,000 images.
static TRAIN_PARTITION: Partition = Partition {
    images_url: "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz",
    images_filename: "fashion-train-images-idx3-ubyte",
    images_sha256: "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888",
    labels_url: "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz",
    labels_filename: "fashion-train-labels-idx1-ubyte",
    labels_sha256: "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9",
    n_samples: N_TRAIN_SAMPLES,
};

/// The test partition: 10,000 images.
static TEST_PARTITION: Partition = Partition {
    images_url: "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz",
    images_filename: "fashion-t10k-images-idx3-ubyte",
    images_sha256: "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b",
    labels_url: "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz",
    labels_filename: "fashion-t10k-labels-idx1-ubyte",
    labels_sha256: "0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34",
    n_samples: N_TEST_SAMPLES,
};

/// Subset selector: the training partition (60,000 images).
const SUBSET_TRAIN: &[&Partition] = &[&TRAIN_PARTITION];

/// Subset selector: the test partition (10,000 images).
const SUBSET_TEST: &[&Partition] = &[&TEST_PARTITION];

/// Subset selector: both partitions (70,000 images, train followed by test).
const SUBSET_ALL: &[&Partition] = &[&TRAIN_PARTITION, &TEST_PARTITION];

/// Loader for the Fashion-MNIST dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::fashion_mnist)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// Fashion-MNIST holds 70,000 grayscale images of clothing from the Zalando catalog. Each image
/// has 28 x 28 pixels and a garment class label. The image size, class count, partition sizes, and
/// file format match [`crate::Mnist`]. Garment classes can look similar. Pullovers, coats, and
/// shirts can be difficult to distinguish.
///
/// ## Columns
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `pixels` | `Bytes` | 784 intensities in row-major order, each in `0..=255` |
/// | `class` | `Integer` | the garment class, `0`-`9` |
///
/// [`FashionMnist::FEATURE_NAMES`] names `pixels`. [`FashionMnist::TARGET`] names `class`.
/// Each image takes 1 row of 784 bytes. Pixel value 0 represents the background.
/// A garment can reach the edge of the image.
/// Reshape a view of a row to `(28, 28)` to read the image without copying the pixels.
/// The dataset has no missing values.
///
/// ## Subsets
///
/// - [`FashionMnist::new`] selects the 60,000 training images.
/// - [`FashionMnist::new_test`] selects the 10,000 test images.
/// - [`FashionMnist::new_all`] selects all 70,000 images, with training images first.
///
/// Train on the training partition and report results on the test partition to compare with
/// published results.
/// Each class has 6,000 training images and 1,000 test images.
/// A random split can change these proportions. Stratify by label to keep the proportions close.
///
/// ## Class Names
///
/// [`FashionMnist::CLASS_NAMES`] maps label codes to class names.
///
/// | Code | Class | Code | Class |
/// |------|-------|------|-------|
/// | `0` | T-shirt/top | `5` | Sandal |
/// | `1` | Trouser | `6` | Shirt |
/// | `2` | Pullover | `7` | Sneaker |
/// | `3` | Dress | `8` | Bag |
/// | `4` | Coat | `9` | Ankle boot |
///
/// ## Source Format
///
/// Each partition has 1 gzip-compressed IDX image file and 1 gzip-compressed IDX label file.
/// Each IDX file starts with a header of big-endian 4-byte integers, followed by the raw bytes.
/// The loader decompresses only the files for the selected subset and caches them with a
/// `fashion-` prefix.
/// The prefix lets [`crate::Mnist`] and `FashionMnist` share a storage directory.
///
/// ## License
///
/// Zalando Research distributes the dataset under the MIT License.
/// See the [Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist).
///
/// ## Citation
///
/// H. Xiao, K. Rasul, and R. Vollgraf (2017). "Fashion-MNIST: a Novel Image Dataset for
/// Benchmarking Machine Learning Algorithms."
/// arXiv:1708.07747. <https://arxiv.org/abs/1708.07747>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::FashionMnist;
///
/// let download_dir = "./fashion_mnist";
///
/// let mut dataset = FashionMnist::new(download_dir);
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
/// let features = table.numeric_matrix(&FashionMnist::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[60000, 784]);
///
/// let scaled = features.mapv(|pixel| pixel / 255.0);
/// assert_eq!(scaled.shape(), &[60000, 784]);
///
/// let classes = table.column(FashionMnist::TARGET).unwrap().as_integer().unwrap();
/// let name = FashionMnist::CLASS_NAMES[classes[0] as usize];
/// println!("the first image shows a {name}");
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
pub struct FashionMnist {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl FashionMnist {
    /// The column the source designates as the model input.
    pub const FEATURE_NAMES: [&'static str; 1] = ["pixels"];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "class";

    /// The name of each garment class, indexed by its class code.
    ///
    /// A code of `3` names `CLASS_NAMES[3]`, which is `"Dress"`. The order is
    /// the one the source defines.
    ///
    /// # Examples
    ///
    /// ```
    /// use dataset_ml::FashionMnist;
    ///
    /// assert_eq!(FashionMnist::CLASS_NAMES[0], "T-shirt/top");
    /// assert_eq!(FashionMnist::CLASS_NAMES[9], "Ankle boot");
    /// ```
    pub const CLASS_NAMES: [&'static str; N_CLASSES] = [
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
    ];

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
        FashionMnist {
            dataset: Dataset::new(storage_dir, move |dir| Self::load_data(dir, subset)),
        }
    }

    /// Get and parse the Fashion-MNIST dataset for the requested subset.
    fn load_data(dir: &str, subset: &'static [&'static Partition]) -> Result<Table, DatasetError> {
        let (pixels, labels) = idx::load_partitions(dir, FASHION_MNIST_DATASET_NAME, subset)?;

        Table::new(
            FASHION_MNIST_DATASET_NAME,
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

impl_ml_dataset!(FashionMnist, "fashion_mnist");
