//! Red wine subset of the Wine Quality dataset.
//!
//! See [`crate::dataset::wine_quality`] for the full dataset description,
//! including the columns, the target, application scenarios, and the source.
//!
//! **Samples:** 1599
//! **Columns:** 12

use crate::DOWNLOAD_RETRIES;
use crate::dataset::wine_quality::parse_wine_data_to_table;
use crate::table::Table;
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use std::fs::File;

/// Number of feature columns.
const N_FEATURES: usize = 11;

/// The URL for the Red Wine Quality dataset.
const RED_WINE_DATA_URL: &str = "https://raw.githubusercontent.com/shrikant-temburwar/Wine-Quality-Dataset/refs/heads/master/winequality-red.csv";

/// Cache filename for the red wine CSV file.
const RED_WINE_QUALITY_FILENAME: &str = "winequality-red.csv";

/// The SHA-256 hash of the red wine quality dataset.
const RED_WINE_QUALITY_SHA256: &str =
    "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e";

/// Loader for the Red Wine Quality dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::wine_quality::red_wine_quality)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset contains physicochemical properties of Portuguese "Vinho Verde" red wine samples
/// and a quality score for each sample.
///
/// ## Columns
///
/// | Name | Type | Description |
/// | --- | --- | --- |
/// | `fixed acidity` | `Numeric` | fixed acidity |
/// | `volatile acidity` | `Numeric` | volatile acidity |
/// | `citric acid` | `Numeric` | citric acid |
/// | `residual sugar` | `Numeric` | residual sugar |
/// | `chlorides` | `Numeric` | chlorides |
/// | `free sulfur dioxide` | `Numeric` | free sulfur dioxide |
/// | `total sulfur dioxide` | `Numeric` | total sulfur dioxide |
/// | `density` | `Numeric` | density |
/// | `pH` | `Numeric` | pH |
/// | `sulphates` | `Numeric` | sulphates |
/// | `alcohol` | `Numeric` | alcohol |
/// | `quality` | `Numeric` | quality score between `0` and `10` |
///
/// [`Self::FEATURE_NAMES`] lists the 11 chemical and physical measurements as inputs.
/// [`Self::TARGET`] gives the `quality` score.
///
/// ## Citation
///
/// Cortez, P., Cerdeira, A., Almeida, F., Matos, T., and Reis, J. (2009).
/// [Wine Quality](https://doi.org/10.24432/C56S3T), UCI Machine Learning Repository.
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::RedWineQuality;
///
/// let download_dir = "./red_wine";
///
/// let mut dataset = RedWineQuality::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 1599);
/// assert_eq!(table.n_columns(), 12);
///
/// let features = table.numeric_matrix(&RedWineQuality::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[1599, 11]);
///
/// let quality = table.column("quality").unwrap().as_numeric().unwrap();
/// assert_eq!(quality.len(), 1599);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("fixed acidity") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 10.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 1599);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 1599);
/// ```
#[derive(Debug)]
pub struct RedWineQuality {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl RedWineQuality {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "quality";

    /// Create a new RedWineQuality instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `RedWineQuality` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        RedWineQuality {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Red Wine Quality dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            RED_WINE_QUALITY_FILENAME,
            "red_wine_quality",
            Some(RED_WINE_QUALITY_SHA256),
            |temp_path| {
                download_to_with_retries(RED_WINE_DATA_URL, temp_path, None, DOWNLOAD_RETRIES)?;
                Ok(temp_path.join(RED_WINE_QUALITY_FILENAME))
            },
        )?;

        let file = File::open(&file_path)?;
        parse_wine_data_to_table("red_wine_quality", file)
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

impl_ml_dataset!(RedWineQuality, "red_wine_quality");
