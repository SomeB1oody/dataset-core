//! Linnerud dataset.
//!
//! A. C. Linnerud collected 3 exercise and 3 physiological measurements for each of 20 men.
//! The task is to predict the physiological measurements from the exercise measurements.
//! The loader reads the exercise and physiological data from separate whitespace-delimited files.
//!
//! **Columns (6):**
//!
//! | Name     | Type      | Description             |
//! |----------|-----------|-------------------------|
//! | `Chins`  | `Numeric` | number of chin-ups      |
//! | `Situps` | `Numeric` | number of sit-ups       |
//! | `Jumps`  | `Numeric` | number of jumping jacks |
//! | `Weight` | `Numeric` | body weight             |
//! | `Waist`  | `Numeric` | waist circumference     |
//! | `Pulse`  | `Numeric` | resting pulse           |
//!
//! The source designates the 3 exercise measurements as the inputs
//! ([`Linnerud::FEATURE_NAMES`](crate::Linnerud::FEATURE_NAMES)) and the 3 physiological measurements as
//! the labels ([`Linnerud::TARGET_NAMES`](crate::Linnerud::TARGET_NAMES)).
//!
//! **Samples:** 20
//! **Application:** Multi-output regression / fitness modeling
//!
//! **Source:** Tenenhaus, M. (1998), *La regression PLS: theorie et pratique*,
//! Paris: Editions Technip.

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use std::path::Path;

/// URL of the Linnerud exercise (feature) file.
const LINNERUD_EXERCISE_URL: &str = "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/linnerud_exercise.csv";

/// URL of the Linnerud physiological (target) file.
const LINNERUD_PHYSIOLOGICAL_URL: &str = "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/linnerud_physiological.csv";

/// The cache filename for the Linnerud exercise (feature) file.
const LINNERUD_EXERCISE_FILENAME: &str = "linnerud_exercise.csv";

/// The cache filename for the Linnerud physiological (target) file.
const LINNERUD_PHYSIOLOGICAL_FILENAME: &str = "linnerud_physiological.csv";

/// The SHA-256 hash of the Linnerud exercise (feature) file.
const LINNERUD_EXERCISE_SHA256: &str =
    "cb8d8c24937643fa2459682efb86c5e667bcd6dd93109eef81964d9e9f11bf8c";

/// The SHA-256 hash of the Linnerud physiological (target) file.
const LINNERUD_PHYSIOLOGICAL_SHA256: &str =
    "2bf7e05c1cd7d0adf0eca1e456941f624bed0a4fc96694d60d0ff7853ec5fcf7";

/// The name of the dataset.
const LINNERUD_DATASET_NAME: &str = "linnerud";

/// The number of columns in each of the 2 files (exercise: 3, physiological: 3).
const N_COLUMNS: usize = 3;

/// Parse one of the Linnerud whitespace-separated files into named columns.
///
/// Each file starts with 1 header row, followed by 20 rows of data.
/// Each data row contains 3 numeric values.
///
/// # Parameters
///
/// - `file_path` - The file to read.
/// - `array_name` - The name this file carries in error messages.
/// - `names` - The column names, in file column order.
fn parse_linnerud_file(
    file_path: &Path,
    array_name: &str,
    names: [&'static str; N_COLUMNS],
) -> Result<Vec<Column>, DatasetError> {
    let content = std::fs::read_to_string(file_path)?;

    let mut values: Vec<Vec<f64>> = vec![Vec::new(); N_COLUMNS];

    // `enumerate` gives 0-based indices. The header is line 1, so data starts at
    // index 1. Its 1-based line number is `idx + 1`.
    for (idx, line) in content.lines().enumerate().skip(1) {
        let line_num = idx + 1;
        if line.trim().is_empty() {
            continue;
        }

        let mut row: Vec<f64> = Vec::new();
        for token in line.split_whitespace() {
            let value: f64 = token.parse().map_err(|e| {
                DatasetError::parse_failed(LINNERUD_DATASET_NAME, array_name, line_num, e)
            })?;
            row.push(value);
        }

        if row.len() != N_COLUMNS {
            return Err(DatasetError::invalid_column_count(
                LINNERUD_DATASET_NAME,
                N_COLUMNS,
                row.len(),
                line_num,
            ));
        }

        for (column, value) in values.iter_mut().zip(row) {
            column.push(value);
        }
    }

    Ok(names
        .iter()
        .zip(values)
        .map(|(&name, column)| Column::new(name, ColumnData::Numeric(Array1::from_vec(column))))
        .collect())
}

/// Loader for the Linnerud dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::linnerud)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The Linnerud dataset records exercise and physiological measurements for 20 middle-aged men in
/// a fitness club. It has 3 exercise features and 3 physiological targets. The 3 targets make this
/// a multi-output regression task.
///
/// ## Columns
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `Chins` | `Numeric` | number of chin-ups |
/// | `Situps` | `Numeric` | number of sit-ups |
/// | `Jumps` | `Numeric` | number of jumping jacks |
/// | `Weight` | `Numeric` | body weight |
/// | `Waist` | `Numeric` | waist circumference |
/// | `Pulse` | `Numeric` | resting pulse |
///
/// [`Linnerud::FEATURE_NAMES`] names the 3 exercise measurements.
/// [`Linnerud::TARGET_NAMES`] names the 3 physiological measurements.
///
/// ## Citation
///
/// M. Tenenhaus (1998). *La regression PLS: theorie et pratique*. Paris, Editions Technip.
/// The source files are `linnerud_exercise.csv` and `linnerud_physiological.csv`.
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Linnerud;
///
/// let download_dir = "./linnerud";
///
/// let mut dataset = Linnerud::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 20);
/// assert_eq!(table.n_columns(), 6);
///
/// let features = table.numeric_matrix(&Linnerud::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[20, 3]);
///
/// let targets = table.numeric_matrix(&Linnerud::TARGET_NAMES).unwrap();
/// assert_eq!(targets.shape(), &[20, 3]);
///
/// let weight = table.column("Weight").unwrap().as_numeric().unwrap();
/// assert_eq!(weight.len(), 20);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("Chins") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 6.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 20);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 20);
/// ```
#[derive(Debug)]
pub struct Linnerud {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Linnerud {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_COLUMNS] = ["Chins", "Situps", "Jumps"];

    /// The columns the source designates as the labels, in source order.
    pub const TARGET_NAMES: [&'static str; N_COLUMNS] = ["Weight", "Waist", "Pulse"];

    /// Create a new Linnerud instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `Linnerud` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        Linnerud {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Linnerud dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        // The exercise and physiological measurements live in 2 separate files.
        // The loader gets and verifies each file independently with SHA-256.
        let exercise_path = acquire_dataset(
            dir,
            LINNERUD_EXERCISE_FILENAME,
            LINNERUD_DATASET_NAME,
            Some(LINNERUD_EXERCISE_SHA256),
            |temp_path| {
                download_to_with_retries(
                    LINNERUD_EXERCISE_URL,
                    temp_path,
                    Some(LINNERUD_EXERCISE_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(LINNERUD_EXERCISE_FILENAME))
            },
        )?;

        let physiological_path = acquire_dataset(
            dir,
            LINNERUD_PHYSIOLOGICAL_FILENAME,
            LINNERUD_DATASET_NAME,
            Some(LINNERUD_PHYSIOLOGICAL_SHA256),
            |temp_path| {
                download_to_with_retries(
                    LINNERUD_PHYSIOLOGICAL_URL,
                    temp_path,
                    Some(LINNERUD_PHYSIOLOGICAL_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(LINNERUD_PHYSIOLOGICAL_FILENAME))
            },
        )?;

        let mut columns = parse_linnerud_file(&exercise_path, "features", Self::FEATURE_NAMES)?;
        columns.extend(parse_linnerud_file(
            &physiological_path,
            "targets",
            Self::TARGET_NAMES,
        )?);

        Table::new(LINNERUD_DATASET_NAME, columns)
    }

    /// Get the parsed table. Load it if the cache is empty.
    ///
    /// # Returns
    ///
    /// - `&Table` - Reference to the cached table.
    ///
    /// # Errors
    ///
    /// Returns `DatasetError` if file access, a download, a hash check, or parsing fails.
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
    pub fn take_data(&mut self) -> Result<Table, DatasetError> {
        self.dataset.load()?;
        Ok(self
            .dataset
            .take()
            .expect("data is present after a successful load"))
    }
}

impl_ml_dataset!(Linnerud, "linnerud");
