//! Cornell Movie Review Polarity dataset (polarity dataset v2.0).
//!
//! Pang and Lee collected 2,000 IMDb movie reviews.
//! The dataset has 1,000 positive and 1,000 negative reviews.
//! Each sample is 1 whole review document, already tokenized and lowercased.
//! Vectorize the text yourself (bag-of-words, TF-IDF, embeddings, and so on)
//! before you use it as model input.
//!
//! **Columns (2):**
//!
//! | Name    | Type     | Description                                     |
//! |---------|----------|-------------------------------------------------|
//! | `text`  | `String` | 1 tokenized review, newlines included         |
//! | `label` | `String` | `positive` (`pos` folder) or `negative` (`neg`) |
//!
//! The source designates the review text as the input
//! ([`MovieReviewPolarity::FEATURE_NAMES`](crate::MovieReviewPolarity::FEATURE_NAMES)) and the sentiment as the label
//! ([`MovieReviewPolarity::TARGET`](crate::MovieReviewPolarity::TARGET)).
//!
//! **Samples:** 2,000 (1,000 positive, 1,000 negative: a balanced split)
//! **Application:** Binary text classification / sentiment analysis
//!
//! **Missing values:** none.
//!
//! **Source:** Cornell movie-review data (polarity dataset v2.0)
//! <http://www.cs.cornell.edu/people/pabo/movie-review-data/>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries, untar_gz};
use ndarray::Array1;
use std::fs;
use std::path::Path;

/// The URL for the polarity dataset v2.0 (a gzip-compressed tarball).
const MOVIE_REVIEW_POLARITY_DATA_URL: &str =
    "http://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz";

/// Name of the compressed archive in the cache. The loader checks its SHA-256 hash.
const MOVIE_REVIEW_POLARITY_ARCHIVE_FILENAME: &str = "review_polarity.tar.gz";

/// The SHA-256 hash of the cached `review_polarity.tar.gz` archive.
const MOVIE_REVIEW_POLARITY_SHA256: &str =
    "fc0dccc2671af5db3c5d8f81f77a1ebfec953ecdd422334062df61ede36b2179";

/// The name of the dataset.
const MOVIE_REVIEW_POLARITY_DATASET_NAME: &str = "movie_review_polarity";

/// The folder inside the archive holding the tokenized reviews (`pos`/`neg` subdirs).
const DATA_SUBDIR: &str = "txt_sentoken";

/// Number of samples.
const N_SAMPLES: usize = 2_000;

/// The class subdirectories paired with their labels, in the fixed
/// (lexicographic) order the loader walks them.
const CLASS_DIRS: [(&str, &str); 2] = [("neg", "negative"), ("pos", "positive")];

/// Loader for the Movie Review Polarity dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::movie_review_polarity)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// Version 2.0 of the polarity dataset (Pang and Lee, 2004) contains 2,000 movie reviews from
/// IMDb. The task is to classify sentiment for each full review. The dataset has 1,000 positive
/// reviews and 1,000 negative reviews. In the `txt_sentoken` source, the reviews use lowercase
/// tokens and contain 1 sentence per line.
///
/// ## Columns
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `text` | `String` | 1 tokenized review, newlines included |
/// | `label` | `String` | `positive` (`pos` folder) or `negative` (`neg`) |
///
/// [`MovieReviewPolarity::FEATURE_NAMES`] names the review text. [`MovieReviewPolarity::TARGET`]
/// names the sentiment label.
/// Use a text vectorizer before you pass a review to a model.
/// The loader reads the neg folder first, then the pos folder. Within each folder, it sorts files
/// by name.
/// The dataset has no missing values.
///
/// ## Citation
///
/// B. Pang and L. Lee (2004). "A Sentimental Education: Sentiment Analysis Using Subjectivity
/// Summarization Based on Minimum Cuts." ACL.
/// Polarity dataset version 2.0. <http://www.cs.cornell.edu/people/pabo/movie-review-data/>.
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::MovieReviewPolarity;
///
/// let download_dir = "./movie_review_polarity";
///
/// let mut dataset = MovieReviewPolarity::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 2000);
/// assert_eq!(table.n_columns(), 2);
///
/// let texts = table.column(MovieReviewPolarity::FEATURE_NAMES[0]).unwrap().as_string().unwrap();
/// assert_eq!(texts.len(), 2000);
/// let labels = table.column(MovieReviewPolarity::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(labels[0], "negative");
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
/// assert_eq!(owned.n_samples(), 2000);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 2000);
/// ```
#[derive(Debug)]
pub struct MovieReviewPolarity {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl MovieReviewPolarity {
    /// The column the source designates as the model input.
    pub const FEATURE_NAMES: [&'static str; 1] = ["text"];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "label";

    /// Create a new MovieReviewPolarity instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `MovieReviewPolarity` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        MovieReviewPolarity {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Movie Review Polarity dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        // The loader caches the compressed tarball as-is, and uses its SHA-256
        // hash as the integrity check.
        let archive_path = acquire_dataset(
            dir,
            MOVIE_REVIEW_POLARITY_ARCHIVE_FILENAME,
            MOVIE_REVIEW_POLARITY_DATASET_NAME,
            Some(MOVIE_REVIEW_POLARITY_SHA256),
            |temp_path| {
                download_to_with_retries(
                    MOVIE_REVIEW_POLARITY_DATA_URL,
                    temp_path,
                    Some(MOVIE_REVIEW_POLARITY_ARCHIVE_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(MOVIE_REVIEW_POLARITY_ARCHIVE_FILENAME))
            },
        )?;

        // The code extracts the archive into a temp dir under `dir`. The temp
        // dir cleans up when it drops.
        let extract_dir = tempfile::Builder::new()
            .prefix("polarity-")
            .tempdir_in(dir)?;
        untar_gz(&archive_path, extract_dir.path())?;

        let data_root = extract_dir.path().join(DATA_SUBDIR);
        let mut texts: Vec<String> = Vec::with_capacity(N_SAMPLES);
        let mut labels: Vec<String> = Vec::with_capacity(N_SAMPLES);

        // The code walks `neg`, then `pos`, and walks files within each folder in
        // lexicographic order. This makes the sample order deterministic.
        for (folder, label) in CLASS_DIRS {
            let class_path = data_root.join(folder);
            for file_name in sorted_file_names(&class_path)? {
                let bytes = fs::read(class_path.join(&file_name))?;
                // Decode each byte as Latin-1 to retain non-UTF-8 bytes.
                let text: String = bytes.iter().map(|&b| b as char).collect();
                texts.push(text);
                labels.push(label.to_string());
            }
        }

        Table::new(
            MOVIE_REVIEW_POLARITY_DATASET_NAME,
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

/// List a directory's regular-file children in lexicographic order.
fn sorted_file_names(path: &Path) -> Result<Vec<String>, DatasetError> {
    let mut names: Vec<String> = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && let Some(name) = entry.file_name().to_str()
        {
            names.push(name.to_string());
        }
    }
    names.sort();
    Ok(names)
}

impl_ml_dataset!(MovieReviewPolarity, "movie_review_polarity");
