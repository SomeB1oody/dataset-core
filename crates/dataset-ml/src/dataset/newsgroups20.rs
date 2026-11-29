//! 20 Newsgroups dataset.
//!
//! The **20 Newsgroups** text-classification benchmark holds about 18,846 Usenet
//! posts, split almost evenly across 20 newsgroups. Each sample is 1 whole
//! post, including the email-style headers. The loader strips nothing.
//! Vectorize the text yourself (bag-of-words, TF-IDF, embeddings, and so on)
//! before you use it as model input.
//!
//! **Columns (2):**
//!
//! | Name    | Type     | Description                                     |
//! |---------|----------|-------------------------------------------------|
//! | `text`  | `String` | 1 raw post, headers included                  |
//! | `label` | `String` | one of the 20 newsgroup names, for example `sci.space` |
//!
//! The source designates the post text as the input
//! ([`Newsgroups20::FEATURE_NAMES`](crate::Newsgroups20::FEATURE_NAMES)) and the newsgroup name as the label
//! ([`Newsgroups20::TARGET`](crate::Newsgroups20::TARGET)).
//!
//! **Samples:** 18,846 total: 11,314 train, 7,532 test (the standard "bydate"
//! chronological split)
//! **Application:** Multi-class text classification (20 classes)
//!
//! **Missing values:** none.
//!
//! All subsets use the same cached archive. The combined subset puts training posts before test posts.
//!
//! **Source:** The `bydate` archive from Jason Rennie.
//! <http://qwone.com/~jason/20Newsgroups/>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries, untar_gz};
use ndarray::Array1;
use std::fs;
use std::path::Path;

/// The URL for the 20 Newsgroups dataset (the `bydate` gzip-compressed tarball).
const NEWSGROUPS20_DATA_URL: &str = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz";

/// The name of the cached archive. The loader caches the `.tar.gz` file as-is,
/// checks its SHA-256 hash for integrity, and re-extracts it in memory on load.
const NEWSGROUPS20_ARCHIVE_FILENAME: &str = "20news-bydate.tar.gz";

/// The SHA-256 hash of the cached `20news-bydate.tar.gz` archive.
const NEWSGROUPS20_SHA256: &str =
    "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610";

/// The name of the dataset.
const NEWSGROUPS20_DATASET_NAME: &str = "newsgroups20";

/// The top-level folder holding the training partition inside the archive.
const TRAIN_DIR: &str = "20news-bydate-train";

/// The top-level folder holding the test partition inside the archive.
const TEST_DIR: &str = "20news-bydate-test";

/// Subset selector: the training partition (11,314 posts).
const SUBSET_TRAIN: &[&str] = &[TRAIN_DIR];

/// Subset selector: the test partition (7,532 posts).
const SUBSET_TEST: &[&str] = &[TEST_DIR];

/// Subset selector: the full dataset (18,846 posts, train followed by test).
const SUBSET_ALL: &[&str] = &[TRAIN_DIR, TEST_DIR];

/// The 20 newsgroup category names (the per-class subdirectory names). Every
/// value of the `label` column is one of these names.
const CATEGORIES: [&str; 20] = [
    "alt.atheism",
    "comp.graphics",
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "comp.windows.x",
    "misc.forsale",
    "rec.autos",
    "rec.motorcycles",
    "rec.sport.baseball",
    "rec.sport.hockey",
    "sci.crypt",
    "sci.electronics",
    "sci.med",
    "sci.space",
    "soc.religion.christian",
    "talk.politics.guns",
    "talk.politics.mideast",
    "talk.politics.misc",
    "talk.religion.misc",
];

/// Return the label for a category name. Return `None` for an unknown name.
fn category_label(name: &str) -> Option<&'static str> {
    CATEGORIES.iter().copied().find(|&c| c == name)
}

/// Loader for the 20 Newsgroups dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::newsgroups20)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset has 18,846 Usenet posts across 20 newsgroups. Topics include `sci.space`,
/// `comp.graphics`, `talk.politics.mideast`, and `rec.sport.hockey`. The loader uses the `bydate`
/// archive for text classification and clustering. The archive groups posts by date into fixed
/// training and test partitions with 11,314 and 7,532 posts. The source removes duplicates and
/// some headers that identify newsgroups.
///
/// ## Subsets
///
/// All subsets use the same cached archive.
///
/// - [`Self::new`] selects the training partition (11,314 posts).
/// - [`Self::new_test`] selects the test partition (7,532 posts).
/// - [`Self::new_all`] selects all 18,846 posts with the training partition first.
///
/// ## Columns
///
/// | Name | Type | Description |
/// | --- | --- | --- |
/// | `text` | `String` | 1 raw post, headers included |
/// | `label` | `String` | 1 of the 20 newsgroup names, for example `sci.space` |
///
/// [`Self::FEATURE_NAMES`] lists the text input. [`Self::TARGET`] gives the newsgroup label. Each
/// post keeps the headers present in the archive, such as `From:` and `Subject:`. The loader
/// decodes the post files as Latin-1. The table has no missing values.
///
/// Convert the post text to numeric features before use as model input.
///
/// ## Citation
///
/// Lang, K. (1995). "NewsWeeder: Learning to Filter Netnews," ICML.
/// Jason Rennie curated the [20 Newsgroups archive](http://qwone.com/~jason/20Newsgroups/).
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Newsgroups20;
///
/// let download_dir = "./newsgroups20";
///
/// let mut dataset = Newsgroups20::new(download_dir); // the train partition
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 11314);
/// assert_eq!(table.n_columns(), 2);
///
/// let texts = table.column(Newsgroups20::FEATURE_NAMES[0]).unwrap().as_string().unwrap();
/// assert_eq!(texts.len(), 11314);
/// let labels = table.column(Newsgroups20::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(labels[0], "alt.atheism");
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("text") {
///         if let dataset_ml::ColumnData::String(values) = column.data_mut() {
///             values[0] = "hello world".to_string();
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 11314);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 11314);
/// ```
#[derive(Debug)]
pub struct Newsgroups20 {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Newsgroups20 {
    /// The column the source designates as the model input.
    pub const FEATURE_NAMES: [&'static str; 1] = ["text"];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "label";

    /// Create a loader for the 11,314 training posts.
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

    /// Create a loader for the 7,532 test posts.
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

    /// Create a loader for the 18,846 posts.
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

    /// Construct an instance whose loader walks the given subset directories.
    fn with_subset(storage_dir: &str, subset_dirs: &'static [&'static str]) -> Self {
        Newsgroups20 {
            dataset: Dataset::new(storage_dir, move |dir| Self::load_data(dir, subset_dirs)),
        }
    }

    /// Get and parse the 20 Newsgroups dataset for the requested subset.
    fn load_data(dir: &str, subset_dirs: &'static [&'static str]) -> Result<Table, DatasetError> {
        // The loader caches the compressed tarball as-is. Its SHA-256 hash is
        // the integrity check.
        let archive_path = acquire_dataset(
            dir,
            NEWSGROUPS20_ARCHIVE_FILENAME,
            NEWSGROUPS20_DATASET_NAME,
            Some(NEWSGROUPS20_SHA256),
            |temp_path| {
                download_to_with_retries(
                    NEWSGROUPS20_DATA_URL,
                    temp_path,
                    Some(NEWSGROUPS20_ARCHIVE_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(NEWSGROUPS20_ARCHIVE_FILENAME))
            },
        )?;

        // The code extracts the archive into a temp dir under `dir`. The temp
        // dir deletes itself when it drops.
        let extract_dir = tempfile::Builder::new().prefix("20news-").tempdir_in(dir)?;
        untar_gz(&archive_path, extract_dir.path())?;

        let mut texts: Vec<String> = Vec::new();
        let mut labels: Vec<String> = Vec::new();

        // The code walks each requested partition, then categories, then files,
        // in a deterministic (lexicographic) order. This keeps the sample
        // ordering stable.
        for subset in subset_dirs {
            let subset_path = extract_dir.path().join(subset);
            for category in sorted_child_names(&subset_path, /* dirs = */ true)? {
                let label = category_label(&category).ok_or_else(|| {
                    DatasetError::invalid_value(NEWSGROUPS20_DATASET_NAME, "category", &category, 0)
                })?;
                let category_path = subset_path.join(&category);
                for file_name in sorted_child_names(&category_path, /* dirs = */ false)? {
                    let bytes = fs::read(category_path.join(&file_name))?;
                    // Decode each byte as Latin-1 to retain non-UTF-8 bytes.
                    let text: String = bytes.iter().map(|&b| b as char).collect();
                    texts.push(text);
                    labels.push(label.to_string());
                }
            }
        }

        Table::new(
            NEWSGROUPS20_DATASET_NAME,
            vec![
                Column::new(
                    Self::FEATURE_NAMES[0],
                    ColumnData::String(Array1::from_vec(texts)),
                ),
                Column::new(Self::TARGET, ColumnData::String(Array1::from_vec(labels))),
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
    /// The method also returns this error if archive extraction fails.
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
    /// The method also returns this error if archive extraction fails.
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
    /// The method also returns this error if archive extraction fails.
    pub fn take_data(&mut self) -> Result<Table, DatasetError> {
        self.dataset.load()?;
        Ok(self
            .dataset
            .take()
            .expect("data is present after a successful load"))
    }
}

/// List directory names if `dirs` is `true`. Otherwise list file names.
/// Sort the names in ascending order.
fn sorted_child_names(path: &Path, dirs: bool) -> Result<Vec<String>, DatasetError> {
    let mut names: Vec<String> = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() == dirs
            && let Some(name) = entry.file_name().to_str()
        {
            names.push(name.to_string());
        }
    }
    names.sort();
    Ok(names)
}

impl_ml_dataset!(Newsgroups20, "newsgroups20");
