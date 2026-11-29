//! Car Evaluation dataset.
//!
//! A simple hierarchical decision model produced this dataset. It evaluates cars
//! using 6 categorical attributes that describe price and technical
//! characteristics. The task is to predict a car's overall acceptability.
//!
//! **Columns (7):**
//!
//! | Name       | Type      | Description                                   |
//! |------------|-----------|-------------------------------------------------|
//! | `buying`   | `String`  | buying price: `vhigh`, `high`, `med`, `low`   |
//! | `maint`    | `String`  | maintenance price: `vhigh`, `high`, `med`, `low` |
//! | `doors`    | `String`  | number of doors: `2`, `3`, `4`, `5more`       |
//! | `persons`  | `String`  | passenger capacity: `2`, `4`, `more`          |
//! | `lug_boot` | `String`  | luggage boot size: `small`, `med`, `big`      |
//! | `safety`   | `String`  | estimated safety: `low`, `med`, `high`        |
//! | `class`    | `String`  | acceptability: `unacc`, `acc`, `good`, `vgood` |
//!
//! The source designates the 6 attributes as the inputs
//! ([`CarEvaluation::FEATURE_NAMES`](crate::CarEvaluation::FEATURE_NAMES)) and `class` as the label
//! ([`CarEvaluation::TARGET`](crate::CarEvaluation::TARGET)).
//!
//! **Samples:** 1,728 (the full cartesian product of the 6 attributes)
//! **Application:** Multi-class classification / car acceptability
//!
//! **Missing values:** none.
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5JP48>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use std::fs::File;

/// The URL for the Car Evaluation dataset (the `car.data` file).
const CAR_EVALUATION_DATA_URL: &str =
    "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data";

/// The name of the cached Car Evaluation dataset file.
const CAR_EVALUATION_FILENAME: &str = "car_evaluation.csv";

/// The SHA-256 hash of the cached Car Evaluation dataset file (`car.data`'s bytes).
const CAR_EVALUATION_SHA256: &str =
    "b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83";

/// The name of the dataset.
const CAR_EVALUATION_DATASET_NAME: &str = "car_evaluation";

/// Number of samples.
const N_SAMPLES: usize = 1_728;

/// Number of categorical features.
const N_FEATURES: usize = 6;

/// Number of columns per record (6 features + 1 label).
const N_COLUMNS: usize = 7;

/// Source column index of the label (`class`). The label is the **last** column.
const LABEL_COLUMN: usize = 6;

/// Categorical feature columns, as `(source column index, name)`, in output order.
/// All 6 features precede the trailing `class` label column.
const FEATURE_COLUMNS: [(usize, &str); N_FEATURES] = [
    (0, "buying"),
    (1, "maint"),
    (2, "doors"),
    (3, "persons"),
    (4, "lug_boot"),
    (5, "safety"),
];

/// Loader for the Car Evaluation dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::car_evaluation)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// A hierarchical decision model generated the Car Evaluation dataset. The model demonstrates DEX,
/// an expert system for decisions with multiple attributes. It relates overall acceptability
/// (`class`) to price (`buying`, `maint`) and technical attributes (`doors`, `persons`,
/// `lug_boot`, `safety`). The dataset includes every combination of the 6 attributes. It has 1,728
/// complete records. Researchers use it to test constructive induction and structure discovery
/// methods.
///
/// ## Columns
///
/// | Name       | Type     | Description                                      |
/// | ---------- | -------- | ------------------------------------------------ |
/// | `buying`   | `String` | buying price: `vhigh`, `high`, `med`, `low`      |
/// | `maint`    | `String` | maintenance price: `vhigh`, `high`, `med`, `low` |
/// | `doors`    | `String` | number of doors: `2`, `3`, `4`, `5more`          |
/// | `persons`  | `String` | passenger capacity: `2`, `4`, `more`             |
/// | `lug_boot` | `String` | luggage boot size: `small`, `med`, `big`         |
/// | `safety`   | `String` | estimated safety: `low`, `med`, `high`           |
/// | `class`    | `String` | `unacc`, `acc`, `good`, or `vgood`               |
///
/// The loader keeps the categorical values as the source spells them.
/// [`Self::FEATURE_NAMES`] lists the 6 inputs. [`Self::TARGET`] names the acceptability label.
///
/// ## Missing Values
///
/// The dataset has no missing values.
///
/// See the [source dataset](https://archive.ics.uci.edu/dataset/19/car+evaluation).
///
/// ## Citation
///
/// Bohanec, M. (1988). Car Evaluation. UCI Machine Learning Repository.
/// <https://doi.org/10.24432/C5JP48>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::CarEvaluation;
///
/// let download_dir = "./car_evaluation";
///
/// let mut dataset = CarEvaluation::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 1728);
/// assert_eq!(table.n_columns(), 7);
///
/// let buying = table.column("buying").unwrap().as_string().unwrap();
/// assert_eq!(buying.len(), 1728);
///
/// let class = table.column(CarEvaluation::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(class.len(), 1728);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("buying") {
///         if let dataset_ml::ColumnData::String(values) = column.data_mut() {
///             values[0] = "low".to_string();
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 1728);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 1728);
/// ```
#[derive(Debug)]
pub struct CarEvaluation {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl CarEvaluation {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] =
        ["buying", "maint", "doors", "persons", "lug_boot", "safety"];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "class";

    /// Create a new CarEvaluation instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `CarEvaluation` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        CarEvaluation {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Car Evaluation dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        // The source file is `car.data`. The loader caches it as
        // `car_evaluation.csv`.
        let file_path = acquire_dataset(
            dir,
            CAR_EVALUATION_FILENAME,
            CAR_EVALUATION_DATASET_NAME,
            Some(CAR_EVALUATION_SHA256),
            |temp_path| {
                download_to_with_retries(
                    CAR_EVALUATION_DATA_URL,
                    temp_path,
                    Some(CAR_EVALUATION_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(CAR_EVALUATION_FILENAME))
            },
        )?;

        // The source is plain comma-separated with no header. There are no missing
        // values.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut features: Vec<Vec<String>> = FEATURE_COLUMNS
            .iter()
            .map(|_| Vec::with_capacity(N_SAMPLES))
            .collect();
        let mut labels: Vec<String> = Vec::with_capacity(N_SAMPLES);

        for (idx, result) in rdr.records().enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(CAR_EVALUATION_DATASET_NAME, e))?;
            let line_num = idx + 1; // Count records from 1.

            // Skip blank lines defensively (for example a trailing newline).
            if record.iter().all(|f| f.is_empty()) {
                continue;
            }

            if record.len() != N_COLUMNS {
                return Err(DatasetError::invalid_column_count(
                    CAR_EVALUATION_DATASET_NAME,
                    N_COLUMNS,
                    record.len(),
                    line_num,
                ));
            }

            // Categorical features, kept verbatim.
            for (values, &(col, name)) in features.iter_mut().zip(FEATURE_COLUMNS.iter()) {
                let value = &record[col];
                if value.is_empty() {
                    return Err(DatasetError::invalid_value(
                        CAR_EVALUATION_DATASET_NAME,
                        name,
                        value,
                        line_num,
                    ));
                }
                values.push(value.to_string());
            }

            // Label, kept verbatim (`unacc`, `acc`, `good`, or `vgood`).
            let label = &record[LABEL_COLUMN];
            if label.is_empty() {
                return Err(DatasetError::invalid_value(
                    CAR_EVALUATION_DATASET_NAME,
                    "class",
                    label,
                    line_num,
                ));
            }
            labels.push(label.to_string());
        }

        // The columns follow the source order: the 6 features, then `class`.
        let mut columns = Vec::with_capacity(N_COLUMNS);
        for (values, &(_col, name)) in features.into_iter().zip(FEATURE_COLUMNS.iter()) {
            columns.push(Column::new(
                name,
                ColumnData::String(Array1::from_vec(values)),
            ));
        }
        columns.push(Column::new(
            Self::TARGET,
            ColumnData::String(Array1::from_vec(labels)),
        ));

        Table::new(CAR_EVALUATION_DATASET_NAME, columns)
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

impl_ml_dataset!(CarEvaluation, "car_evaluation");
