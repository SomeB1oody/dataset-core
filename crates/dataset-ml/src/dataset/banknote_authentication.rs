//! Banknote Authentication dataset.
//!
//! The dataset holds features extracted from images of genuine and forged
//! banknote-like specimens. Researchers digitized the images with an
//! industrial camera normally used for print inspection. They then used a
//! Wavelet Transform tool to derive 4 continuous statistics from each
//! image. The task is to predict the class of a specimen from those 4
//! features.
//!
//! **Columns (5):**
//!
//! | Name       | Type      | Description                               |
//! |------------|-----------|--------------------------------------------|
//! | `variance` | `Numeric` | variance of the Wavelet-Transformed image |
//! | `skewness` | `Numeric` | skewness of the Wavelet-Transformed image |
//! | `curtosis` | `Numeric` | curtosis of the Wavelet-Transformed image |
//! | `entropy`  | `Numeric` | entropy of the image                      |
//! | `class`    | `Integer` | raw class code, `0` or `1`                |
//!
//! `curtosis` keeps the source's spelling. UCI names the attribute that way.
//!
//! The source designates the 4 statistics as the inputs
//! ([`BanknoteAuthentication::FEATURE_NAMES`](crate::BanknoteAuthentication::FEATURE_NAMES)) and `class` as the label
//! ([`BanknoteAuthentication::TARGET`](crate::BanknoteAuthentication::TARGET)).
//!
//! **Samples:** 1372 total (762 of class `0`, 610 of class `1`)
//! **Application:** Binary classification / banknote authentication
//!
//! **Missing values:** none.
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C55P57>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries, unzip};
use ndarray::Array1;
use std::fs::File;

use csv::ReaderBuilder;

/// The URL for the Banknote Authentication dataset.
///
/// This is the UCI static package. It is a ZIP archive that contains a single
/// file, `data_banknote_authentication.txt`.
///
/// # Citation
///
/// V. Lohweg. "Banknote Authentication," UCI Machine Learning Repository,
/// \[Online\]. Available: <https://doi.org/10.24432/C55P57>
const BANKNOTE_AUTHENTICATION_DATA_URL: &str =
    "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip";

/// The filename used for the downloaded ZIP archive inside the temp directory.
const BANKNOTE_AUTHENTICATION_ZIP_FILENAME: &str = "banknote_authentication.zip";

/// The name of the only file inside the archive, holding all 1372 records.
const BANKNOTE_AUTHENTICATION_SOURCE_FILENAME: &str = "data_banknote_authentication.txt";

/// The name of the final cached Banknote Authentication dataset file.
const BANKNOTE_AUTHENTICATION_FILENAME: &str = "banknote_authentication.csv";

/// The SHA-256 hash of the Banknote Authentication dataset file
/// (`data_banknote_authentication.txt`).
const BANKNOTE_AUTHENTICATION_SHA256: &str =
    "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9";

/// The name of the dataset.
const BANKNOTE_AUTHENTICATION_DATASET_NAME: &str = "banknote_authentication";

/// Number of samples.
const N_SAMPLES: usize = 1372;

/// The number of numeric features per sample.
const N_FEATURES: usize = 4;

/// The number of columns per CSV record (4 features + 1 label).
const N_COLUMNS: usize = N_FEATURES + 1;

/// Loader for the Banknote Authentication dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::banknote_authentication)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// Researchers used an industrial camera to digitize images of 1,372 genuine or forged
/// banknote-like specimens. The camera produced grayscale images of 400 x 400 pixels at about 660
/// dpi. Researchers applied a wavelet transform to each image. The 4 features are the variance,
/// skewness, curtosis, and entropy of the transformed image.
///
/// ## Columns
///
/// | Name       | Type      | Description                               |
/// | ---------- | --------- | ----------------------------------------- |
/// | `variance` | `Numeric` | variance of the wavelet-transformed image |
/// | `skewness` | `Numeric` | skewness of the wavelet-transformed image |
/// | `curtosis` | `Numeric` | kurtosis of the wavelet-transformed image |
/// | `entropy`  | `Numeric` | entropy of the image                      |
/// | `class`    | `Integer` | raw class code, `0` or `1`                |
///
/// [`Self::FEATURE_NAMES`] lists the 4 statistics. [`Self::TARGET`] names the class code.
/// The loader keeps the source spelling of `curtosis`. UCI gives no mapping from class codes to
/// genuine and forged notes.
///
/// ## Missing Values
///
/// The dataset has no missing values.
///
/// See the [source dataset](https://archive.ics.uci.edu/dataset/267/banknote+authentication).
///
/// ## Citation
///
/// Lohweg, V. (2013). Banknote Authentication.
/// UCI Machine Learning Repository. <https://doi.org/10.24432/C55P57>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::BanknoteAuthentication;
///
/// let download_dir = "./banknote_authentication";
///
/// let mut dataset = BanknoteAuthentication::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 1372);
/// assert_eq!(table.n_columns(), 5);
///
/// let features = table.numeric_matrix(&BanknoteAuthentication::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[1372, 4]);
///
/// let class = table.column(BanknoteAuthentication::TARGET).unwrap().as_integer().unwrap();
/// assert_eq!(class.len(), 1372);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("variance") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 0.5;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 1372);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 1372);
/// ```
#[derive(Debug)]
pub struct BanknoteAuthentication {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl BanknoteAuthentication {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] =
        ["variance", "skewness", "curtosis", "entropy"];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "class";

    /// Create a new BanknoteAuthentication instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `BanknoteAuthentication` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        BanknoteAuthentication {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Banknote Authentication dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            BANKNOTE_AUTHENTICATION_FILENAME,
            BANKNOTE_AUTHENTICATION_DATASET_NAME,
            Some(BANKNOTE_AUTHENTICATION_SHA256),
            |temp_path| {
                download_to_with_retries(
                    BANKNOTE_AUTHENTICATION_DATA_URL,
                    temp_path,
                    Some(BANKNOTE_AUTHENTICATION_ZIP_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                unzip(
                    &temp_path.join(BANKNOTE_AUTHENTICATION_ZIP_FILENAME),
                    temp_path,
                )?;
                Ok(temp_path.join(BANKNOTE_AUTHENTICATION_SOURCE_FILENAME))
            },
        )?;

        // The CSV file has no header. Each row ends with the class code.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut features: Vec<Vec<f64>> = (0..N_FEATURES)
            .map(|_| Vec::with_capacity(N_SAMPLES))
            .collect();
        let mut labels: Vec<i64> = Vec::with_capacity(N_SAMPLES);

        for (idx, result) in rdr.records().enumerate() {
            let record = result.map_err(|e| {
                DatasetError::csv_read_error(BANKNOTE_AUTHENTICATION_DATASET_NAME, e)
            })?;
            let line_num = idx + 1; // Count records from 1.

            // Skip blank lines defensively (for example a trailing newline).
            if record.iter().all(|f| f.is_empty()) {
                continue;
            }

            if record.len() != N_COLUMNS {
                return Err(DatasetError::invalid_column_count(
                    BANKNOTE_AUTHENTICATION_DATASET_NAME,
                    N_COLUMNS,
                    record.len(),
                    line_num,
                ));
            }

            // 4 numeric features.
            for (col, name) in Self::FEATURE_NAMES.iter().enumerate() {
                let value: f64 = record[col].trim().parse().map_err(|e| {
                    DatasetError::parse_failed(
                        BANKNOTE_AUTHENTICATION_DATASET_NAME,
                        name,
                        line_num,
                        e,
                    )
                })?;
                features[col].push(value);
            }

            // Label, kept as the raw `0`/`1` code the source records.
            let raw_label = record[N_FEATURES].trim();
            let label: u8 = raw_label.parse().map_err(|e| {
                DatasetError::parse_failed(
                    BANKNOTE_AUTHENTICATION_DATASET_NAME,
                    "class",
                    line_num,
                    e,
                )
            })?;
            if label > 1 {
                return Err(DatasetError::invalid_value(
                    BANKNOTE_AUTHENTICATION_DATASET_NAME,
                    "class",
                    raw_label,
                    line_num,
                ));
            }
            labels.push(i64::from(label));
        }

        let mut columns: Vec<Column> = Vec::with_capacity(N_COLUMNS);
        for (name, values) in Self::FEATURE_NAMES.into_iter().zip(features) {
            columns.push(Column::new(
                name,
                ColumnData::Numeric(Array1::from_vec(values)),
            ));
        }
        columns.push(Column::new(
            Self::TARGET,
            ColumnData::Integer(Array1::from_vec(labels)),
        ));

        Table::new(BANKNOTE_AUTHENTICATION_DATASET_NAME, columns)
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

impl_ml_dataset!(BanknoteAuthentication, "banknote_authentication");
