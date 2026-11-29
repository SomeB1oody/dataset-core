//! Breast Cancer Wisconsin (Diagnostic) dataset.
//!
//! This dataset's features come from a digitized image of a fine needle
//! aspirate (FNA) of a breast mass. They describe characteristics of the cell
//! nuclei in the image. The task is to predict whether a tumor is malignant or
//! benign.
//!
//! The source measures 10 properties of each cell nucleus: `radius`, `texture`,
//! `perimeter`, `area`, `smoothness`, `compactness`, `concavity`,
//! `concave_points`, `symmetry`, and `fractal_dimension`. The source reports 3 statistics per property.
//! It reports the mean (`_mean`), standard error (`_se`), and mean of the 3 largest values (`_worst`). This gives 30 feature columns.
//!
//! **Columns (31):**
//!
//! | Name | Type | Description |
//! |------|------|-------------|
//! | `diagnosis` | `String` | `malignant` or `benign` |
//! | `radius_mean` | `Numeric` | mean of `radius` |
//! | `texture_mean` | `Numeric` | mean of `texture` |
//! | `perimeter_mean` | `Numeric` | mean of `perimeter` |
//! | `area_mean` | `Numeric` | mean of `area` |
//! | `smoothness_mean` | `Numeric` | mean of `smoothness` |
//! | `compactness_mean` | `Numeric` | mean of `compactness` |
//! | `concavity_mean` | `Numeric` | mean of `concavity` |
//! | `concave_points_mean` | `Numeric` | mean of `concave_points` |
//! | `symmetry_mean` | `Numeric` | mean of `symmetry` |
//! | `fractal_dimension_mean` | `Numeric` | mean of `fractal_dimension` |
//! | `radius_se` | `Numeric` | standard error of `radius` |
//! | `texture_se` | `Numeric` | standard error of `texture` |
//! | `perimeter_se` | `Numeric` | standard error of `perimeter` |
//! | `area_se` | `Numeric` | standard error of `area` |
//! | `smoothness_se` | `Numeric` | standard error of `smoothness` |
//! | `compactness_se` | `Numeric` | standard error of `compactness` |
//! | `concavity_se` | `Numeric` | standard error of `concavity` |
//! | `concave_points_se` | `Numeric` | standard error of `concave_points` |
//! | `symmetry_se` | `Numeric` | standard error of `symmetry` |
//! | `fractal_dimension_se` | `Numeric` | standard error of `fractal_dimension` |
//! | `radius_worst` | `Numeric` | worst value of `radius` |
//! | `texture_worst` | `Numeric` | worst value of `texture` |
//! | `perimeter_worst` | `Numeric` | worst value of `perimeter` |
//! | `area_worst` | `Numeric` | worst value of `area` |
//! | `smoothness_worst` | `Numeric` | worst value of `smoothness` |
//! | `compactness_worst` | `Numeric` | worst value of `compactness` |
//! | `concavity_worst` | `Numeric` | worst value of `concavity` |
//! | `concave_points_worst` | `Numeric` | worst value of `concave_points` |
//! | `symmetry_worst` | `Numeric` | worst value of `symmetry` |
//! | `fractal_dimension_worst` | `Numeric` | worst value of `fractal_dimension` |
//!
//! The source designates the 30 cell-nucleus measurements as the inputs
//! ([`BreastCancer::FEATURE_NAMES`](crate::BreastCancer::FEATURE_NAMES)) and `diagnosis` as the label
//! ([`BreastCancer::TARGET`](crate::BreastCancer::TARGET)).
//!
//! **Samples:** 569 total (212 malignant, 357 benign)
//! **Application:** Binary classification / tumor diagnosis
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5DW2B>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use serde::Deserialize;
use std::fs::File;

/// The URL for the Breast Cancer Wisconsin (Diagnostic) dataset.
///
/// # Citation
///
/// W. Wolberg, O. Mangasarian, N. Street, and W. Street. "Breast Cancer
/// Wisconsin (Diagnostic)," UCI Machine Learning Repository, \[Online\].
/// Available: <https://doi.org/10.24432/C5DW2B>
const BREAST_CANCER_DATA_URL: &str =
    "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data";

/// The name of the Breast Cancer dataset file.
const BREAST_CANCER_FILENAME: &str = "breast_cancer.csv";

/// The SHA-256 hash of the Breast Cancer dataset file.
const BREAST_CANCER_SHA256: &str =
    "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a";

/// The name of the dataset
const BREAST_CANCER_DATASET_NAME: &str = "breast_cancer";

/// The number of features per sample (10 measurements x {mean, se, worst}).
const N_FEATURES: usize = 30;

/// A Breast Cancer record in the source column order.
#[derive(Deserialize)]
struct BreastCancerRecord {
    /// The sample ID. This field consumes the first CSV column positionally.
    /// It is not a feature. The loader never reads it.
    #[allow(dead_code)]
    id: u64,
    /// Source diagnosis code, `M` or `B`.
    diagnosis: String,
    /// Mean for radius.
    radius_mean: f64,
    /// Mean for texture.
    texture_mean: f64,
    /// Mean for perimeter.
    perimeter_mean: f64,
    /// Mean for area.
    area_mean: f64,
    /// Mean for smoothness.
    smoothness_mean: f64,
    /// Mean for compactness.
    compactness_mean: f64,
    /// Mean for concavity.
    concavity_mean: f64,
    /// Mean for concave points.
    concave_points_mean: f64,
    /// Mean for symmetry.
    symmetry_mean: f64,
    /// Mean for fractal dimension.
    fractal_dimension_mean: f64,
    /// Standard error for radius.
    radius_se: f64,
    /// Standard error for texture.
    texture_se: f64,
    /// Standard error for perimeter.
    perimeter_se: f64,
    /// Standard error for area.
    area_se: f64,
    /// Standard error for smoothness.
    smoothness_se: f64,
    /// Standard error for compactness.
    compactness_se: f64,
    /// Standard error for concavity.
    concavity_se: f64,
    /// Standard error for concave points.
    concave_points_se: f64,
    /// Standard error for symmetry.
    symmetry_se: f64,
    /// Standard error for fractal dimension.
    fractal_dimension_se: f64,
    /// Mean of the 3 largest values for radius.
    radius_worst: f64,
    /// Mean of the 3 largest values for texture.
    texture_worst: f64,
    /// Mean of the 3 largest values for perimeter.
    perimeter_worst: f64,
    /// Mean of the 3 largest values for area.
    area_worst: f64,
    /// Mean of the 3 largest values for smoothness.
    smoothness_worst: f64,
    /// Mean of the 3 largest values for compactness.
    compactness_worst: f64,
    /// Mean of the 3 largest values for concavity.
    concavity_worst: f64,
    /// Mean of the 3 largest values for concave points.
    concave_points_worst: f64,
    /// Mean of the 3 largest values for symmetry.
    symmetry_worst: f64,
    /// Mean of the 3 largest values for fractal dimension.
    fractal_dimension_worst: f64,
}

/// Loader for the Breast Cancer Wisconsin (Diagnostic) dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::breast_cancer)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The features describe cell nuclei in a digitized image of a fine-needle aspirate from a breast
/// mass. The source measures 10 properties of each nucleus, including radius, texture, perimeter,
/// area, and smoothness. The other properties are compactness, concavity, concave points,
/// symmetry, and fractal dimension. Each property has 3 summaries: the mean, the standard error,
/// and the mean of its 3 largest values. These summaries give 30 feature columns.
///
/// ## Columns
///
/// | Name                      | Type      | Description                                         |
/// | ------------------------- | --------- | --------------------------------------------------- |
/// | `diagnosis`               | `String`  | `malignant` or `benign`                             |
/// | `radius_mean`             | `Numeric` | mean of `radius`                                    |
/// | `texture_mean`            | `Numeric` | mean of `texture`                                   |
/// | `perimeter_mean`          | `Numeric` | mean of `perimeter`                                 |
/// | `area_mean`               | `Numeric` | mean of `area`                                      |
/// | `smoothness_mean`         | `Numeric` | mean of `smoothness`                                |
/// | `compactness_mean`        | `Numeric` | mean of `compactness`                               |
/// | `concavity_mean`          | `Numeric` | mean of `concavity`                                 |
/// | `concave_points_mean`     | `Numeric` | mean of `concave_points`                            |
/// | `symmetry_mean`           | `Numeric` | mean of `symmetry`                                  |
/// | `fractal_dimension_mean`  | `Numeric` | mean of `fractal_dimension`                         |
/// | `radius_se`               | `Numeric` | standard error of `radius`                          |
/// | `texture_se`              | `Numeric` | standard error of `texture`                         |
/// | `perimeter_se`            | `Numeric` | standard error of `perimeter`                       |
/// | `area_se`                 | `Numeric` | standard error of `area`                            |
/// | `smoothness_se`           | `Numeric` | standard error of `smoothness`                      |
/// | `compactness_se`          | `Numeric` | standard error of `compactness`                     |
/// | `concavity_se`            | `Numeric` | standard error of `concavity`                       |
/// | `concave_points_se`       | `Numeric` | standard error of `concave_points`                  |
/// | `symmetry_se`             | `Numeric` | standard error of `symmetry`                        |
/// | `fractal_dimension_se`    | `Numeric` | standard error of `fractal_dimension`               |
/// | `radius_worst`            | `Numeric` | mean of the 3 largest values of `radius`            |
/// | `texture_worst`           | `Numeric` | mean of the 3 largest values of `texture`           |
/// | `perimeter_worst`         | `Numeric` | mean of the 3 largest values of `perimeter`         |
/// | `area_worst`              | `Numeric` | mean of the 3 largest values of `area`              |
/// | `smoothness_worst`        | `Numeric` | mean of the 3 largest values of `smoothness`        |
/// | `compactness_worst`       | `Numeric` | mean of the 3 largest values of `compactness`       |
/// | `concavity_worst`         | `Numeric` | mean of the 3 largest values of `concavity`         |
/// | `concave_points_worst`    | `Numeric` | mean of the 3 largest values of `concave_points`    |
/// | `symmetry_worst`          | `Numeric` | mean of the 3 largest values of `symmetry`          |
/// | `fractal_dimension_worst` | `Numeric` | mean of the 3 largest values of `fractal_dimension` |
///
/// [`Self::FEATURE_NAMES`] lists the 30 measurements. [`Self::TARGET`] names the diagnosis label.
/// Each source record starts with a sample ID. The loader drops that ID.
///
/// ## Citation
///
/// Wolberg, W., Mangasarian, O., Street, N., and Street, W. (1995).
/// Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository.
/// <https://doi.org/10.24432/C5DW2B>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::BreastCancer;
///
/// let download_dir = "./breast_cancer";
///
/// let mut dataset = BreastCancer::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 569);
/// assert_eq!(table.n_columns(), 31);
///
/// let features = table.numeric_matrix(&BreastCancer::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[569, 30]);
///
/// let diagnosis = table.column(BreastCancer::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(diagnosis.len(), 569);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("radius_mean") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 15.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 569);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 569);
/// ```
#[derive(Debug)]
pub struct BreastCancer {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl BreastCancer {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "radius_mean",
        "texture_mean",
        "perimeter_mean",
        "area_mean",
        "smoothness_mean",
        "compactness_mean",
        "concavity_mean",
        "concave_points_mean",
        "symmetry_mean",
        "fractal_dimension_mean",
        "radius_se",
        "texture_se",
        "perimeter_se",
        "area_se",
        "smoothness_se",
        "compactness_se",
        "concavity_se",
        "concave_points_se",
        "symmetry_se",
        "fractal_dimension_se",
        "radius_worst",
        "texture_worst",
        "perimeter_worst",
        "area_worst",
        "smoothness_worst",
        "compactness_worst",
        "concavity_worst",
        "concave_points_worst",
        "symmetry_worst",
        "fractal_dimension_worst",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "diagnosis";

    /// Create a new BreastCancer instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `BreastCancer` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        BreastCancer {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Breast Cancer dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            BREAST_CANCER_FILENAME,
            BREAST_CANCER_DATASET_NAME,
            Some(BREAST_CANCER_SHA256),
            |temp_path| {
                download_to_with_retries(
                    BREAST_CANCER_DATA_URL,
                    temp_path,
                    Some(BREAST_CANCER_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(BREAST_CANCER_FILENAME))
            },
        )?;

        // The csv crate deserializes each row into the struct. `wdbc.data` has no
        // header row, so the loader disables header handling.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut features = Vec::new();
        let mut diagnoses = Vec::new();

        for (idx, result) in rdr.deserialize::<BreastCancerRecord>().enumerate() {
            let BreastCancerRecord {
                id: _,
                diagnosis,
                radius_mean,
                texture_mean,
                perimeter_mean,
                area_mean,
                smoothness_mean,
                compactness_mean,
                concavity_mean,
                concave_points_mean,
                symmetry_mean,
                fractal_dimension_mean,
                radius_se,
                texture_se,
                perimeter_se,
                area_se,
                smoothness_se,
                compactness_se,
                concavity_se,
                concave_points_se,
                symmetry_se,
                fractal_dimension_se,
                radius_worst,
                texture_worst,
                perimeter_worst,
                area_worst,
                smoothness_worst,
                compactness_worst,
                concavity_worst,
                concave_points_worst,
                symmetry_worst,
                fractal_dimension_worst,
            } = result.map_err(|e| DatasetError::csv_read_error(BREAST_CANCER_DATASET_NAME, e))?;
            let line_num = idx + 1; // Count records from 1.

            features.extend_from_slice(&[
                radius_mean,
                texture_mean,
                perimeter_mean,
                area_mean,
                smoothness_mean,
                compactness_mean,
                concavity_mean,
                concave_points_mean,
                symmetry_mean,
                fractal_dimension_mean,
                radius_se,
                texture_se,
                perimeter_se,
                area_se,
                smoothness_se,
                compactness_se,
                concavity_se,
                concave_points_se,
                symmetry_se,
                fractal_dimension_se,
                radius_worst,
                texture_worst,
                perimeter_worst,
                area_worst,
                smoothness_worst,
                compactness_worst,
                concavity_worst,
                concave_points_worst,
                symmetry_worst,
                fractal_dimension_worst,
            ]);

            diagnoses.push(
                match diagnosis.as_str() {
                    "M" => "malignant",
                    "B" => "benign",
                    other => {
                        return Err(DatasetError::invalid_value(
                            BREAST_CANCER_DATASET_NAME,
                            "diagnosis",
                            other,
                            line_num,
                        ));
                    }
                }
                .to_string(),
            );
        }

        // The source lists the diagnosis before the 30 measurements.
        let mut columns = Vec::with_capacity(N_FEATURES + 1);
        columns.push(Column::new(
            Self::TARGET,
            ColumnData::String(Array1::from_vec(diagnoses)),
        ));
        for (index, &name) in Self::FEATURE_NAMES.iter().enumerate() {
            let values: Vec<f64> = features[index..]
                .iter()
                .step_by(N_FEATURES)
                .copied()
                .collect();
            columns.push(Column::new(
                name,
                ColumnData::Numeric(Array1::from_vec(values)),
            ));
        }

        Table::new(BREAST_CANCER_DATASET_NAME, columns)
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

impl_ml_dataset!(BreastCancer, "breast_cancer");
