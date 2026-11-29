//! Ionosphere dataset.
//!
//! A radar system in Goose Bay, Labrador, measured returns from the ionosphere.
//! A return that shows structure has the source label `g` (good).
//! A return that passes through the ionosphere has the source label `b` (bad).
//! The task is to predict the label from 34 continuous features.
//!
//! The system processed each received signal with an autocorrelation function.
//! It used 17 pulse numbers. Each pulse gives 2 attributes: the real part and
//! the imaginary part of the complex electromagnetic signal. The source
//! normalizes the values to about `-1..=1`.
//!
//! **Columns (35):**
//!
//! | Name | Type | Description |
//! |------|------|-------------|
//! | `attribute_1` | `Numeric` | pulse 1, real part (`0` or `1`) |
//! | `attribute_2` | `Numeric` | pulse 1, imaginary part (constant `0` here) |
//! | `attribute_3` | `Numeric` | pulse 2, real part |
//! | `attribute_4` | `Numeric` | pulse 2, imaginary part |
//! | `attribute_5` | `Numeric` | pulse 3, real part |
//! | `attribute_6` | `Numeric` | pulse 3, imaginary part |
//! | `attribute_7` | `Numeric` | pulse 4, real part |
//! | `attribute_8` | `Numeric` | pulse 4, imaginary part |
//! | `attribute_9` | `Numeric` | pulse 5, real part |
//! | `attribute_10` | `Numeric` | pulse 5, imaginary part |
//! | `attribute_11` | `Numeric` | pulse 6, real part |
//! | `attribute_12` | `Numeric` | pulse 6, imaginary part |
//! | `attribute_13` | `Numeric` | pulse 7, real part |
//! | `attribute_14` | `Numeric` | pulse 7, imaginary part |
//! | `attribute_15` | `Numeric` | pulse 8, real part |
//! | `attribute_16` | `Numeric` | pulse 8, imaginary part |
//! | `attribute_17` | `Numeric` | pulse 9, real part |
//! | `attribute_18` | `Numeric` | pulse 9, imaginary part |
//! | `attribute_19` | `Numeric` | pulse 10, real part |
//! | `attribute_20` | `Numeric` | pulse 10, imaginary part |
//! | `attribute_21` | `Numeric` | pulse 11, real part |
//! | `attribute_22` | `Numeric` | pulse 11, imaginary part |
//! | `attribute_23` | `Numeric` | pulse 12, real part |
//! | `attribute_24` | `Numeric` | pulse 12, imaginary part |
//! | `attribute_25` | `Numeric` | pulse 13, real part |
//! | `attribute_26` | `Numeric` | pulse 13, imaginary part |
//! | `attribute_27` | `Numeric` | pulse 14, real part |
//! | `attribute_28` | `Numeric` | pulse 14, imaginary part |
//! | `attribute_29` | `Numeric` | pulse 15, real part |
//! | `attribute_30` | `Numeric` | pulse 15, imaginary part |
//! | `attribute_31` | `Numeric` | pulse 16, real part |
//! | `attribute_32` | `Numeric` | pulse 16, imaginary part |
//! | `attribute_33` | `Numeric` | pulse 17, real part |
//! | `attribute_34` | `Numeric` | pulse 17, imaginary part |
//! | `class` | `String` | `good` or `bad` |
//!
//! The source designates the 34 attributes as the inputs
//! ([`Ionosphere::FEATURE_NAMES`](crate::Ionosphere::FEATURE_NAMES)) and `class` as the label
//! ([`Ionosphere::TARGET`](crate::Ionosphere::TARGET)).
//!
//! The first 2 attributes are degenerate in this collection. `attribute_1`
//! holds `0` or `1`. `attribute_2` is always `0`. The loader keeps both
//! verbatim, so the schema matches the source exactly.
//!
//! **Samples:** 351 total (225 good, 126 bad)
//! **Application:** Binary classification / radar return quality
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5W01B>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use std::fs::File;

use csv::ReaderBuilder;

/// The URL for the Ionosphere dataset (the `ionosphere.data` file).
///
/// # Citation
///
/// V. Sigillito, S. Wing, L. Hutton, and K. Baker. "Ionosphere," UCI Machine
/// Learning Repository, \[Online\]. Available: <https://doi.org/10.24432/C5W01B>
const IONOSPHERE_DATA_URL: &str =
    "https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data";

/// The name of the cached Ionosphere dataset file.
const IONOSPHERE_FILENAME: &str = "ionosphere.csv";

/// The SHA-256 hash of the cached Ionosphere dataset file (`ionosphere.data`'s bytes).
const IONOSPHERE_SHA256: &str = "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd";

/// The name of the dataset.
const IONOSPHERE_DATASET_NAME: &str = "ionosphere";

/// Number of samples.
const N_SAMPLES: usize = 351;

/// Number of numeric features.
const N_FEATURES: usize = 34;

/// Number of columns per record (34 features + 1 label).
const N_COLUMNS: usize = 35;

/// Source column index of the label (`class`). The label is the **last** column.
const LABEL_COLUMN: usize = 34;

/// Loader for the Ionosphere dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::ionosphere)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// A radar system in Goose Bay, Labrador, collected these measurements. It used a phased array of
/// 16 high-frequency antennas and about 6.4 kilowatts of transmitted power. The radar targeted
/// free electrons in the ionosphere. The `good` label marks returns that show evidence of
/// structure in the ionosphere. The `bad` label marks signals that pass through it without
/// evidence of structure.
///
/// The system used autocorrelation to process the signals by pulse time and pulse number. It
/// recorded 17 pulse numbers. The real and imaginary components for each pulse give 34 continuous
/// features.
///
/// ## Columns
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `attribute_1` | `Numeric` | pulse 1, real part (`0` or `1`) |
/// | `attribute_2` | `Numeric` | pulse 1, imaginary part (constant `0` here) |
/// | `attribute_3` | `Numeric` | pulse 2, real part |
/// | `attribute_4` | `Numeric` | pulse 2, imaginary part |
/// | `attribute_5` | `Numeric` | pulse 3, real part |
/// | `attribute_6` | `Numeric` | pulse 3, imaginary part |
/// | `attribute_7` | `Numeric` | pulse 4, real part |
/// | `attribute_8` | `Numeric` | pulse 4, imaginary part |
/// | `attribute_9` | `Numeric` | pulse 5, real part |
/// | `attribute_10` | `Numeric` | pulse 5, imaginary part |
/// | `attribute_11` | `Numeric` | pulse 6, real part |
/// | `attribute_12` | `Numeric` | pulse 6, imaginary part |
/// | `attribute_13` | `Numeric` | pulse 7, real part |
/// | `attribute_14` | `Numeric` | pulse 7, imaginary part |
/// | `attribute_15` | `Numeric` | pulse 8, real part |
/// | `attribute_16` | `Numeric` | pulse 8, imaginary part |
/// | `attribute_17` | `Numeric` | pulse 9, real part |
/// | `attribute_18` | `Numeric` | pulse 9, imaginary part |
/// | `attribute_19` | `Numeric` | pulse 10, real part |
/// | `attribute_20` | `Numeric` | pulse 10, imaginary part |
/// | `attribute_21` | `Numeric` | pulse 11, real part |
/// | `attribute_22` | `Numeric` | pulse 11, imaginary part |
/// | `attribute_23` | `Numeric` | pulse 12, real part |
/// | `attribute_24` | `Numeric` | pulse 12, imaginary part |
/// | `attribute_25` | `Numeric` | pulse 13, real part |
/// | `attribute_26` | `Numeric` | pulse 13, imaginary part |
/// | `attribute_27` | `Numeric` | pulse 14, real part |
/// | `attribute_28` | `Numeric` | pulse 14, imaginary part |
/// | `attribute_29` | `Numeric` | pulse 15, real part |
/// | `attribute_30` | `Numeric` | pulse 15, imaginary part |
/// | `attribute_31` | `Numeric` | pulse 16, real part |
/// | `attribute_32` | `Numeric` | pulse 16, imaginary part |
/// | `attribute_33` | `Numeric` | pulse 17, real part |
/// | `attribute_34` | `Numeric` | pulse 17, imaginary part |
/// | `class` | `String` | `good` or `bad` |
///
/// [`Ionosphere::FEATURE_NAMES`] names the 34 signal attributes. [`Ionosphere::TARGET`] names the
/// `class` label.
/// The signal values range from about `-1` to `1`. The `attribute_1` column contains 0 or 1. The
/// `attribute_2` column always contains 0.
/// The loader maps the source labels `g` and `b` to `good` and `bad`.
///
/// ## Citation
///
/// V. Sigillito, S. Wing, L. Hutton, and K. Baker. "Ionosphere." UCI Machine Learning Repository.
/// <https://doi.org/10.24432/C5W01B>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Ionosphere;
///
/// let download_dir = "./ionosphere";
///
/// let mut dataset = Ionosphere::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 351);
/// assert_eq!(table.n_columns(), 35);
///
/// let features = table.numeric_matrix(&Ionosphere::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[351, 34]);
///
/// let class = table.column(Ionosphere::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(class.len(), 351);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("attribute_1") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 0.5;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 351);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 351);
/// ```
#[derive(Debug)]
pub struct Ionosphere {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Ionosphere {
    /// The columns the source designates as the model inputs, in source order.
    /// The source numbers its attributes from 1.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "attribute_1",
        "attribute_2",
        "attribute_3",
        "attribute_4",
        "attribute_5",
        "attribute_6",
        "attribute_7",
        "attribute_8",
        "attribute_9",
        "attribute_10",
        "attribute_11",
        "attribute_12",
        "attribute_13",
        "attribute_14",
        "attribute_15",
        "attribute_16",
        "attribute_17",
        "attribute_18",
        "attribute_19",
        "attribute_20",
        "attribute_21",
        "attribute_22",
        "attribute_23",
        "attribute_24",
        "attribute_25",
        "attribute_26",
        "attribute_27",
        "attribute_28",
        "attribute_29",
        "attribute_30",
        "attribute_31",
        "attribute_32",
        "attribute_33",
        "attribute_34",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "class";

    /// Create a new Ionosphere instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - an `Ionosphere` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        Ionosphere {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Ionosphere dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        // The source file is `ionosphere.data`. The cache stores it as
        // `ionosphere.csv`.
        let file_path = acquire_dataset(
            dir,
            IONOSPHERE_FILENAME,
            IONOSPHERE_DATASET_NAME,
            Some(IONOSPHERE_SHA256),
            |temp_path| {
                download_to_with_retries(
                    IONOSPHERE_DATA_URL,
                    temp_path,
                    Some(IONOSPHERE_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(IONOSPHERE_FILENAME))
            },
        )?;

        // The source is plain comma-separated with no header.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut features: Vec<f64> = Vec::with_capacity(N_SAMPLES * N_FEATURES);
        let mut classes: Vec<String> = Vec::with_capacity(N_SAMPLES);

        for (idx, result) in rdr.records().enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(IONOSPHERE_DATASET_NAME, e))?;
            let line_num = idx + 1; // Count records from 1.

            // Skip blank lines defensively (for example a trailing newline).
            if record.iter().all(|f| f.is_empty()) {
                continue;
            }

            if record.len() != N_COLUMNS {
                return Err(DatasetError::invalid_column_count(
                    IONOSPHERE_DATASET_NAME,
                    N_COLUMNS,
                    record.len(),
                    line_num,
                ));
            }

            for col in 0..N_FEATURES {
                let value: f64 = record[col].parse().map_err(|e| {
                    DatasetError::parse_failed(
                        IONOSPHERE_DATASET_NAME,
                        &format!("attribute_{}", col + 1),
                        line_num,
                        e,
                    )
                })?;
                features.push(value);
            }

            // Label, mapped from the source's single-letter code to a readable name.
            let label = match &record[LABEL_COLUMN] {
                "g" => "good",
                "b" => "bad",
                other => {
                    return Err(DatasetError::invalid_value(
                        IONOSPHERE_DATASET_NAME,
                        "class",
                        other,
                        line_num,
                    ));
                }
            };
            classes.push(label.to_string());
        }

        // The source lists the 34 attributes first and the class last.
        let mut columns = Vec::with_capacity(N_COLUMNS);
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
        columns.push(Column::new(
            Self::TARGET,
            ColumnData::String(Array1::from_vec(classes)),
        ));

        Table::new(IONOSPHERE_DATASET_NAME, columns)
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

impl_ml_dataset!(Ionosphere, "ionosphere");
