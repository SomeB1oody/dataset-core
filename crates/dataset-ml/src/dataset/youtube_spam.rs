//! YouTube Spam Collection dataset.
//!
//! This is a set of YouTube comments, tagged as legitimate (`ham`) or spam. The
//! comments come from the comment sections of 5 popular music videos,
//! collected for spam research. Each sample is 1 raw comment body. Vectorize
//! the text yourself (bag-of-words, TF-IDF, embeddings, and so on) before you
//! use it as model input.
//!
//! **Columns (2):**
//!
//! | Name    | Type     | Description                                |
//! |---------|----------|--------------------------------------------|
//! | `text`  | `String` | the raw comment body (source `CONTENT`)    |
//! | `label` | `String` | `ham` (source `CLASS` `0`) or `spam` (`1`) |
//!
//! The source also holds `COMMENT_ID`, `AUTHOR`, and `DATE`. The table does not
//! carry them.
//!
//! The source designates the comment text as the input
//! ([`YoutubeSpam::FEATURE_NAMES`](crate::YoutubeSpam::FEATURE_NAMES)) and the tag as the label
//! ([`YoutubeSpam::TARGET`](crate::YoutubeSpam::TARGET)).
//!
//! **Samples:** 1,956 (951 ham, 1,005 spam)
//! **Application:** Binary text classification / spam detection
//!
//! **Missing values:** none.
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5F591>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries, unzip};
use ndarray::Array1;
use std::fs::File;
use std::io::Write as _;

/// The URL for the YouTube Spam Collection dataset (a ZIP archive).
const YOUTUBE_SPAM_DATA_URL: &str = "https://archive.ics.uci.edu/ml/machine-learning-databases/00380/YouTube-Spam-Collection-v1.zip";

/// The name of the downloaded ZIP archive (inside the temp dir).
const YOUTUBE_SPAM_ZIP_FILENAME: &str = "YouTube-Spam-Collection-v1.zip";

/// CSV filenames in the order the loader combines them.
const YOUTUBE_SPAM_SOURCE_FILENAMES: [&str; 5] = [
    "Youtube01-Psy.csv",
    "Youtube02-KatyPerry.csv",
    "Youtube03-LMFAO.csv",
    "Youtube04-Eminem.csv",
    "Youtube05-Shakira.csv",
];

/// The name of the cached YouTube Spam dataset file (the 5 per-video CSVs
/// concatenated in order).
const YOUTUBE_SPAM_FILENAME: &str = "youtube_spam.csv";

/// The SHA-256 hash of the cached YouTube Spam dataset file (the 5 source CSVs
/// concatenated in order).
const YOUTUBE_SPAM_SHA256: &str =
    "f172e32ca7b4ecadb926df0c836dbe6c6485c519a47a5e7d7f719f2b3553906b";

/// The name of the dataset.
const YOUTUBE_SPAM_DATASET_NAME: &str = "youtube_spam";

/// Number of samples.
const N_SAMPLES: usize = 1_956;

/// Number of columns per record (`COMMENT_ID`, `AUTHOR`, `DATE`, `CONTENT`, `CLASS`).
const N_COLUMNS: usize = 5;

/// Source column index of the comment text (`CONTENT`).
const CONTENT_COLUMN: usize = 3;

/// Source column index of the class label (`CLASS`).
const CLASS_COLUMN: usize = 4;

/// Loader for the YouTube Spam Collection dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::youtube_spam)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The YouTube Spam Collection contains 1,956 comments from 5 popular music videos by Psy, Katy
/// Perry, LMFAO, Eminem, and Shakira. The videos were among the 10 most viewed in the second half
/// of 2015. Researchers assigned each comment a label of `ham` for legitimate comments or `spam`.
/// The task is to classify each comment by label.
///
/// ## Columns
///
/// | Name | Type | Description |
/// | --- | --- | --- |
/// | `text` | `String` | raw comment body (source `CONTENT`) |
/// | `label` | `String` | `ham` (source `CLASS` `0`) or `spam` (`1`) |
///
/// [`Self::FEATURE_NAMES`] lists the comment text as input. [`Self::TARGET`] gives the comment
/// label. The table has no missing values.
///
/// The loader reads `CONTENT` and `CLASS` from the source. The source also lists `COMMENT_ID`,
/// `AUTHOR`, and `DATE`. Convert the comment text to numeric features before use as model input.
///
/// ## Citation
///
/// Alberto, T., Lochter, J., and Almeida, T. (2017).
/// [YouTube Spam Collection](https://doi.org/10.24432/C5F591), UCI Machine Learning Repository.
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::YoutubeSpam;
///
/// let download_dir = "./youtube_spam";
///
/// let mut dataset = YoutubeSpam::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 1956);
/// assert_eq!(table.n_columns(), 2);
///
/// let texts = table.column(YoutubeSpam::FEATURE_NAMES[0]).unwrap().as_string().unwrap();
/// assert_eq!(texts.len(), 1956);
/// let labels = table.column(YoutubeSpam::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(labels[0], "spam");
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
/// assert_eq!(owned.n_samples(), 1956);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 1956);
/// ```
#[derive(Debug)]
pub struct YoutubeSpam {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl YoutubeSpam {
    /// The column the source designates as the model input.
    pub const FEATURE_NAMES: [&'static str; 1] = ["text"];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "label";

    /// Create a new YoutubeSpam instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `YoutubeSpam` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        YoutubeSpam {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the YouTube Spam dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        // Download the ZIP, extract it, and concatenate the 5 per-video CSVs,
        // in a fixed order, into one corpus file. This lets 1 pinned SHA-256
        // cover the whole dataset. The loader caches the result as
        // `youtube_spam.csv`.
        let file_path = acquire_dataset(
            dir,
            YOUTUBE_SPAM_FILENAME,
            YOUTUBE_SPAM_DATASET_NAME,
            Some(YOUTUBE_SPAM_SHA256),
            |temp_path| {
                download_to_with_retries(
                    YOUTUBE_SPAM_DATA_URL,
                    temp_path,
                    Some(YOUTUBE_SPAM_ZIP_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                unzip(&temp_path.join(YOUTUBE_SPAM_ZIP_FILENAME), temp_path)?;

                // Concatenate the raw bytes of the 5 source CSVs in order. Each
                // file ends with a newline, so the byte concatenation is a valid
                // CSV whose SHA-256 is stable across platforms.
                let combined_path = temp_path.join(YOUTUBE_SPAM_FILENAME);
                let mut combined = File::create(&combined_path)?;
                for name in YOUTUBE_SPAM_SOURCE_FILENAMES {
                    let bytes = std::fs::read(temp_path.join(name))?;
                    combined.write_all(&bytes)?;
                }
                combined.flush()?;

                Ok(combined_path)
            },
        )?;

        // Keep CSV quote handling because a comment can contain a newline.
        // Skip each of the 5 headers when reading the combined file.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut texts: Vec<String> = Vec::with_capacity(N_SAMPLES);
        let mut labels: Vec<String> = Vec::with_capacity(N_SAMPLES);

        for (idx, result) in rdr.records().enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(YOUTUBE_SPAM_DATASET_NAME, e))?;
            let line_num = idx + 1;

            // Skip blank lines, for example a trailing newline.
            if record.iter().all(|f| f.is_empty()) {
                continue;
            }

            if record.len() != N_COLUMNS {
                return Err(DatasetError::invalid_column_count(
                    YOUTUBE_SPAM_DATASET_NAME,
                    N_COLUMNS,
                    record.len(),
                    line_num,
                ));
            }

            // Each of the 5 concatenated files starts with the same header row.
            // Skip every occurrence of it.
            if &record[0] == "COMMENT_ID" {
                continue;
            }

            // Map the source `CLASS` code to a readable name (`0` = legitimate,
            // `1` = spam). This matches `SmsSpam`'s `ham`/`spam` labels.
            let label = match &record[CLASS_COLUMN] {
                "0" => "ham",
                "1" => "spam",
                other => {
                    return Err(DatasetError::invalid_value(
                        YOUTUBE_SPAM_DATASET_NAME,
                        "CLASS",
                        other,
                        line_num,
                    ));
                }
            };
            labels.push(label.to_string());

            // Comment text, kept verbatim.
            texts.push(record[CONTENT_COLUMN].to_string());
        }

        Table::new(
            YOUTUBE_SPAM_DATASET_NAME,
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

impl_ml_dataset!(YoutubeSpam, "youtube_spam");
