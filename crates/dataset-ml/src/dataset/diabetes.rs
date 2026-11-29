//! Diabetes dataset.
//!
//! The dataset has 10 initial measurements for each of 442 diabetes patients.
//! The target measures disease progression 1 year after the initial measurements.
//!
//! For each feature column, the loader subtracts its mean.
//! It then divides the centered values by their L2 norm.
//! Each feature column has a mean of 0 and a sum of squares of 1.
//! The loader keeps the target in its original units.
//!
//! **Columns (11):**
//!
//! | Name     | Type      | Description                                                      |
//! |----------|-----------|----------------------------------------------------------------------|
//! | `age`    | `Numeric` | standardized age in years                                        |
//! | `sex`    | `Numeric` | standardized sex                                                 |
//! | `bmi`    | `Numeric` | standardized body mass index                                     |
//! | `bp`     | `Numeric` | standardized average blood pressure                              |
//! | `s1`     | `Numeric` | standardized tc, total serum cholesterol                         |
//! | `s2`     | `Numeric` | standardized ldl, low-density lipoproteins                       |
//! | `s3`     | `Numeric` | standardized hdl, high-density lipoproteins                      |
//! | `s4`     | `Numeric` | standardized tch, total cholesterol / HDL                        |
//! | `s5`     | `Numeric` | standardized ltg, possibly log of serum triglycerides level      |
//! | `s6`     | `Numeric` | standardized glu, blood sugar level                              |
//! | `target` | `Numeric` | disease progression 1 year after baseline, unscaled, 25 to 346 |
//!
//! The source designates the 10 baseline variables as the inputs
//! ([`Diabetes::FEATURE_NAMES`](crate::Diabetes::FEATURE_NAMES)) and `target` as the label
//! ([`Diabetes::TARGET`](crate::Diabetes::TARGET)).
//!
//! **Samples:** 442
//! **Application:** Regression / disease progression prediction
//!
//! **Source:** Bradley Efron, Trevor Hastie, Iain Johnstone and Robert Tibshirani
//! (2004), "Least Angle Regression," *Annals of Statistics* (with discussion),
//! 407 to 499. <https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use serde::Deserialize;
use std::fs::File;

/// URL of the original tab-separated Diabetes dataset.
const DIABETES_DATA_URL: &str = "https://www4.stat.ncsu.edu/~boos/var.select/diabetes.tab.txt";

/// The name of the Diabetes dataset file.
const DIABETES_FILENAME: &str = "diabetes.tab";

/// The SHA-256 hash of the Diabetes dataset file.
const DIABETES_SHA256: &str = "4733febee697862c22139cdac87478a300ce0d101593deb07ed6c0f3328a99cd";

/// The name of the dataset.
const DIABETES_DATASET_NAME: &str = "diabetes";

/// The number of feature columns per sample.
const N_FEATURES: usize = 10;

/// A Diabetes record in the source column order.
#[derive(Deserialize)]
struct DiabetesRecord {
    /// Age in years before scaling.
    age: f64,
    /// Source sex value.
    sex: f64,
    /// Body mass index before scaling.
    bmi: f64,
    /// Average blood pressure before scaling.
    bp: f64,
    /// Total serum cholesterol before scaling.
    s1: f64,
    /// Low-density lipoproteins before scaling.
    s2: f64,
    /// High-density lipoproteins before scaling.
    s3: f64,
    /// Ratio of total cholesterol to HDL before scaling.
    s4: f64,
    /// Source LTG measurement before scaling.
    s5: f64,
    /// Blood glucose before scaling.
    s6: f64,
    /// Disease progression 1 year after the initial measurements.
    y: f64,
}

/// Loader for the Diabetes dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::diabetes)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// Researchers recorded 10 baseline variables for each of 442 diabetes patients. The variables
/// include age, sex, body mass index, average blood pressure, and 6 blood serum measurements. The
/// regression target measures disease progression 1 year after baseline.
///
/// The loader subtracts the mean from each feature column. It divides the centered values by their
/// L2 norm. Each resulting column has mean 0 and a sum of squares of 1, subject to rounding. The
/// loader keeps the target in its original units.
///
/// ## Columns
///
/// | Name     | Type      | Description                                                        |
/// | -------- | --------- | ------------------------------------------------------------------ |
/// | `age`    | `Numeric` | standardized age (originally in years)                             |
/// | `sex`    | `Numeric` | standardized sex                                                   |
/// | `bmi`    | `Numeric` | standardized body mass index                                       |
/// | `bp`     | `Numeric` | standardized average blood pressure                                |
/// | `s1`     | `Numeric` | standardized total serum cholesterol                               |
/// | `s2`     | `Numeric` | standardized low-density lipoproteins                              |
/// | `s3`     | `Numeric` | standardized high-density lipoproteins                             |
/// | `s4`     | `Numeric` | standardized ratio of total cholesterol to HDL cholesterol         |
/// | `s5`     | `Numeric` | standardized `ltg`, which may be the log of serum triglycerides    |
/// | `s6`     | `Numeric` | standardized blood sugar                                           |
/// | `target` | `Numeric` | unscaled disease progression 1 year after baseline, from 25 to 346 |
///
/// The loader standardizes all 10 input columns. The standardized values have no units.
/// [`Self::FEATURE_NAMES`] lists the inputs. [`Self::TARGET`] names the unscaled target.
///
/// See the [source dataset](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html).
///
/// ## Citation
///
/// Efron, B., Hastie, T., Johnstone, I., and Tibshirani, R. (2004). "Least Angle Regression."
/// *The Annals of Statistics*, 32(2), 407-499, with discussion.
/// <https://doi.org/10.1214/009053604000000067>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Diabetes;
///
/// let download_dir = "./diabetes";
///
/// let mut dataset = Diabetes::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 442);
/// assert_eq!(table.n_columns(), 11);
///
/// let features = table.numeric_matrix(&Diabetes::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[442, 10]);
///
/// let target = table.column(Diabetes::TARGET).unwrap().as_numeric().unwrap();
/// assert_eq!(target.len(), 442);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("age") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 0.05;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 442);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 442);
/// ```
#[derive(Debug)]
pub struct Diabetes {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Diabetes {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "target";

    /// Create a new Diabetes instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `Diabetes` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        Diabetes {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Diabetes dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            DIABETES_FILENAME,
            DIABETES_DATASET_NAME,
            Some(DIABETES_SHA256),
            |temp_path| {
                download_to_with_retries(
                    DIABETES_DATA_URL,
                    temp_path,
                    Some(DIABETES_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(DIABETES_FILENAME))
            },
        )?;

        // The source is tab-separated with a header row, so skip the header.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new()
            .delimiter(b'\t')
            .has_headers(false)
            .from_reader(file);

        // Collect the raw feature rows and targets first. Standardization needs a
        // full pass over each column to compute its mean and norm.
        let mut raw: Vec<[f64; N_FEATURES]> = Vec::new();
        let mut targets: Vec<f64> = Vec::new();

        for result in rdr.deserialize::<DiabetesRecord>().skip(1) {
            let DiabetesRecord {
                age,
                sex,
                bmi,
                bp,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                y,
            } = result.map_err(|e| DatasetError::csv_read_error(DIABETES_DATASET_NAME, e))?;

            raw.push([age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]);
            targets.push(y);
        }

        let n_samples = targets.len();

        // Center each feature column, then divide by its L2 norm.
        let n_f = n_samples as f64;
        let mut means = [0.0f64; N_FEATURES];
        for row in &raw {
            for (m, &v) in means.iter_mut().zip(row.iter()) {
                *m += v;
            }
        }
        for m in &mut means {
            *m /= n_f;
        }

        let mut norms = [0.0f64; N_FEATURES];
        for row in &raw {
            for (j, norm) in norms.iter_mut().enumerate() {
                let centered = row[j] - means[j];
                *norm += centered * centered;
            }
        }
        for norm in &mut norms {
            *norm = norm.sqrt();
        }

        let mut features: [Vec<f64>; N_FEATURES] =
            std::array::from_fn(|_| Vec::with_capacity(n_samples));
        for row in &raw {
            for (j, &v) in row.iter().enumerate() {
                features[j].push((v - means[j]) / norms[j]);
            }
        }

        let mut columns: Vec<Column> = Self::FEATURE_NAMES
            .iter()
            .zip(features)
            .map(|(&name, values)| Column::new(name, ColumnData::Numeric(Array1::from_vec(values))))
            .collect();
        columns.push(Column::new(
            Self::TARGET,
            ColumnData::Numeric(Array1::from_vec(targets)),
        ));

        Table::new(DIABETES_DATASET_NAME, columns)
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

impl_ml_dataset!(Diabetes, "diabetes");
