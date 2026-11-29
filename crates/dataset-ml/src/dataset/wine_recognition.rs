//! Wine Recognition dataset.
//!
//! The samples come from 3 wine cultivars in the same Italian region.
//! Each sample contains measurements of 13 constituents.
//! The task is to predict the cultivar from the measurements.
//!
//! **Columns (14):**
//!
//! | Name                           | Type      | Description                                       |
//! |--------------------------------|-----------|---------------------------------------------------|
//! | `class`                        | `String`  | `class_1`, `class_2`, or `class_3` (the cultivar) |
//! | `alcohol`                      | `Numeric` | alcohol content                                   |
//! | `malic_acid`                   | `Numeric` | malic acid content                                |
//! | `ash`                          | `Numeric` | ash content                                       |
//! | `alcalinity_of_ash`            | `Numeric` | alcalinity of the ash                             |
//! | `magnesium`                    | `Numeric` | magnesium content                                 |
//! | `total_phenols`                | `Numeric` | total phenol content                              |
//! | `flavanoids`                   | `Numeric` | flavanoid content                                 |
//! | `nonflavanoid_phenols`         | `Numeric` | nonflavanoid phenol content                       |
//! | `proanthocyanins`              | `Numeric` | proanthocyanin content                            |
//! | `color_intensity`              | `Numeric` | color intensity                                   |
//! | `hue`                          | `Numeric` | hue                                               |
//! | `od280_od315_of_diluted_wines` | `Numeric` | OD280/OD315 ratio of diluted wines                |
//! | `proline`                      | `Numeric` | proline content                                   |
//!
//! The source designates the 13 constituents as the inputs
//! ([`WineRecognition::FEATURE_NAMES`](crate::WineRecognition::FEATURE_NAMES)) and `class` as the label
//! ([`WineRecognition::TARGET`](crate::WineRecognition::TARGET)).
//!
//! **Samples:** 178 total (59 of class 1, 71 of class 2, 48 of class 3)
//!
//! **Application:** Multi-class classification / cultivar recognition
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5PC7J>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use serde::Deserialize;
use std::fs::File;

/// The URL for the Wine Recognition dataset.
///
/// # Citation
///
/// S. Aeberhard and M. Forina. "Wine," UCI Machine Learning Repository, \[Online\].
/// Available: <https://doi.org/10.24432/C5PC7J>
const WINE_RECOGNITION_DATA_URL: &str =
    "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data";

/// The name of the Wine Recognition dataset file.
const WINE_RECOGNITION_FILENAME: &str = "wine_recognition.csv";

/// The SHA-256 hash of the Wine Recognition dataset file.
const WINE_RECOGNITION_SHA256: &str =
    "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659";

/// The name of the dataset
const WINE_RECOGNITION_DATASET_NAME: &str = "wine_recognition";

/// The number of features per sample (13 chemical constituents).
const N_FEATURES: usize = 13;

/// A Wine Recognition record in the source column order.
#[derive(Deserialize)]
struct WineRecognitionRecord {
    /// Source cultivar code, from 1 to 3.
    class: String,
    /// Alcohol.
    alcohol: f64,
    /// Malic acid.
    malic_acid: f64,
    /// Ash.
    ash: f64,
    /// Ash alkalinity.
    alcalinity_of_ash: f64,
    /// Magnesium.
    magnesium: f64,
    /// Total phenols.
    total_phenols: f64,
    /// Flavanoids.
    flavanoids: f64,
    /// Nonflavanoid phenols.
    nonflavanoid_phenols: f64,
    /// Proanthocyanins.
    proanthocyanins: f64,
    /// Color intensity.
    color_intensity: f64,
    /// Hue.
    hue: f64,
    /// Ratio of OD280 to OD315 for diluted wine.
    od280_od315_of_diluted_wines: f64,
    /// Proline.
    proline: f64,
}

/// Loader for the Wine Recognition dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::wine_recognition)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset comes from a chemical analysis of wines from the same region of Italy. The wines
/// come from 3 cultivars. The analysis measured the quantities of 13 constituents. The
/// classification task is to identify the cultivar.
///
/// ## Columns
///
/// | Name | Type | Description |
/// | --- | --- | --- |
/// | `class` | `String` | `class_1`, `class_2`, or `class_3` (the cultivar) |
/// | `alcohol` | `Numeric` | alcohol content |
/// | `malic_acid` | `Numeric` | malic acid content |
/// | `ash` | `Numeric` | ash content |
/// | `alcalinity_of_ash` | `Numeric` | alcalinity of the ash |
/// | `magnesium` | `Numeric` | magnesium content |
/// | `total_phenols` | `Numeric` | total phenol content |
/// | `flavanoids` | `Numeric` | flavanoid content |
/// | `nonflavanoid_phenols` | `Numeric` | nonflavanoid phenol content |
/// | `proanthocyanins` | `Numeric` | proanthocyanin content |
/// | `color_intensity` | `Numeric` | color intensity |
/// | `hue` | `Numeric` | hue |
/// | `od280_od315_of_diluted_wines` | `Numeric` | OD280/OD315 ratio of diluted wines |
/// | `proline` | `Numeric` | proline content |
///
/// [`Self::FEATURE_NAMES`] lists the 13 constituent measurements as inputs. [`Self::TARGET`] gives
/// the cultivar label.
///
/// ## Citation
///
/// Aeberhard, S. and Forina, M.
/// [Wine](https://doi.org/10.24432/C5PC7J), UCI Machine Learning Repository.
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::WineRecognition;
///
/// let download_dir = "./wine_recognition";
///
/// let mut dataset = WineRecognition::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 178);
/// assert_eq!(table.n_columns(), 14);
///
/// let features = table.numeric_matrix(&WineRecognition::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[178, 13]);
///
/// let class = table.column(WineRecognition::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(class.len(), 178);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("alcohol") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 13.5;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 178);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 178);
/// ```
#[derive(Debug)]
pub struct WineRecognition {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl WineRecognition {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "alcohol",
        "malic_acid",
        "ash",
        "alcalinity_of_ash",
        "magnesium",
        "total_phenols",
        "flavanoids",
        "nonflavanoid_phenols",
        "proanthocyanins",
        "color_intensity",
        "hue",
        "od280_od315_of_diluted_wines",
        "proline",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "class";

    /// Create a new WineRecognition instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `WineRecognition` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        WineRecognition {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Wine Recognition dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            WINE_RECOGNITION_FILENAME,
            WINE_RECOGNITION_DATASET_NAME,
            Some(WINE_RECOGNITION_SHA256),
            |temp_path| {
                download_to_with_retries(
                    WINE_RECOGNITION_DATA_URL,
                    temp_path,
                    Some(WINE_RECOGNITION_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(WINE_RECOGNITION_FILENAME))
            },
        )?;

        // `wine.data` has no header row, so every line is a record. Do not skip
        // the first one.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut features = Vec::new();
        let mut classes = Vec::new();

        for (idx, result) in rdr.deserialize::<WineRecognitionRecord>().enumerate() {
            let WineRecognitionRecord {
                class,
                alcohol,
                malic_acid,
                ash,
                alcalinity_of_ash,
                magnesium,
                total_phenols,
                flavanoids,
                nonflavanoid_phenols,
                proanthocyanins,
                color_intensity,
                hue,
                od280_od315_of_diluted_wines,
                proline,
            } = result
                .map_err(|e| DatasetError::csv_read_error(WINE_RECOGNITION_DATASET_NAME, e))?;
            let line_num = idx + 1; // Count records from 1.

            features.extend_from_slice(&[
                alcohol,
                malic_acid,
                ash,
                alcalinity_of_ash,
                magnesium,
                total_phenols,
                flavanoids,
                nonflavanoid_phenols,
                proanthocyanins,
                color_intensity,
                hue,
                od280_od315_of_diluted_wines,
                proline,
            ]);

            classes.push(
                match class.as_str() {
                    "1" => "class_1",
                    "2" => "class_2",
                    "3" => "class_3",
                    other => {
                        return Err(DatasetError::invalid_value(
                            WINE_RECOGNITION_DATASET_NAME,
                            Self::TARGET,
                            other,
                            line_num,
                        ));
                    }
                }
                .to_string(),
            );
        }

        // The source lists the class before the 13 constituents.
        let mut columns = Vec::with_capacity(N_FEATURES + 1);
        columns.push(Column::new(
            Self::TARGET,
            ColumnData::String(Array1::from_vec(classes)),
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

        Table::new(WINE_RECOGNITION_DATASET_NAME, columns)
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

impl_ml_dataset!(WineRecognition, "wine_recognition");
