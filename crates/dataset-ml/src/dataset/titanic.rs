//! Titanic survival dataset.
//!
//! The dataset holds passenger records from the Kaggle `Titanic: Machine
//! Learning from Disaster` competition. The task is to predict survival on
//! the RMS Titanic.
//!
//! **Columns (12):**
//!
//! | Name          | Type      | Description                           |
//! |---------------|-----------|----------------------------------------|
//! | `PassengerId` | `Numeric` | passenger record number               |
//! | `Survived`    | `Numeric` | `0.0` for died, `1.0` for survived    |
//! | `Pclass`      | `Numeric` | ticket class: `1`, `2`, or `3`        |
//! | `Name`        | `String`  | passenger name                        |
//! | `Sex`         | `String`  | `male` or `female`                    |
//! | `Age`         | `Numeric` | age in years                          |
//! | `SibSp`       | `Numeric` | count of siblings and spouses aboard  |
//! | `Parch`       | `Numeric` | count of parents and children aboard  |
//! | `Ticket`      | `String`  | ticket number                         |
//! | `Fare`        | `Numeric` | passenger fare                        |
//! | `Cabin`       | `String`  | cabin number                          |
//! | `Embarked`    | `String`  | port of embarkation: `C`, `Q`, or `S` |
//!
//! The source designates 10 columns as the inputs
//! ([`Titanic::FEATURE_NAMES`](crate::Titanic::FEATURE_NAMES)) and `Survived` as the label
//! ([`Titanic::TARGET`](crate::Titanic::TARGET)).
//!
//! **Samples:** 891
//! **Application:** Binary classification / survival prediction
//!
//! **Missing values:** a missing numeric field becomes `NaN`. A missing text
//! field becomes an empty string. The source omits `Age`, `Cabin`, and
//! `Embarked` values.
//!
//! **Source:** Kaggle competition
//! <https://www.kaggle.com/c/titanic/data>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use serde::Deserialize;
use std::fs::File;

/// The URL for the Titanic dataset.
const TITANIC_DATA_URL: &str =
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv";

/// The name of the Titanic dataset file.
const TITANIC_FILENAME: &str = "titanic.csv";

/// The SHA-256 hash of the Titanic dataset file.
const TITANIC_SHA256: &str = "4a437fde05fe5264e1701a7387ac6fb75393772ba38bb2c9c566405af5af4bd7";

/// The name of the dataset
const TITANIC_DATASET_NAME: &str = "titanic";

/// A Titanic record in the source column order.
#[derive(Deserialize)]
struct TitanicRecord {
    /// Source passenger ID.
    passenger_id: Option<f64>,
    /// Survival code.
    survived: Option<f64>,
    /// Ticket class.
    pclass: Option<f64>,
    /// Name.
    name: String,
    /// Sex.
    sex: String,
    /// Age.
    age: Option<f64>,
    /// Number of siblings and spouses aboard.
    sib_sp: Option<f64>,
    /// Number of parents and children aboard.
    parch: Option<f64>,
    /// Ticket.
    ticket: String,
    /// Ticket fare.
    fare: Option<f64>,
    /// Cabin.
    cabin: String,
    /// Port of embarkation.
    embarked: String,
}

/// Loader for the Titanic dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::titanic)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The RMS Titanic struck an iceberg during its maiden voyage and sank on April 15, 1912. The ship
/// had too few lifeboats for the people aboard. More than 1,500 passengers and crew died. The
/// dataset links passenger attributes to their survival outcomes.
///
/// ## Columns
///
/// | Name | Type | Description |
/// | --- | --- | --- |
/// | `PassengerId` | `Numeric` | passenger record number |
/// | `Survived` | `Numeric` | `0.0` if the passenger died, `1.0` if the passenger survived |
/// | `Pclass` | `Numeric` | ticket class: `1`, `2`, or `3` |
/// | `Name` | `String` | passenger name |
/// | `Sex` | `String` | `male` or `female` |
/// | `Age` | `Numeric` | age in years |
/// | `SibSp` | `Numeric` | count of siblings and spouses aboard |
/// | `Parch` | `Numeric` | count of parents and children aboard |
/// | `Ticket` | `String` | ticket number |
/// | `Fare` | `Numeric` | passenger fare |
/// | `Cabin` | `String` | cabin number |
/// | `Embarked` | `String` | port of embarkation: `C`, `Q`, or `S` |
///
/// [`Self::FEATURE_NAMES`] lists 10 passenger attributes. [`Self::TARGET`] gives the `Survived`
/// label. The `PassengerId` column identifies each record.
///
/// The source omits some `Age`, `Cabin`, and `Embarked` values. The loader stores a missing
/// numeric value as `NaN` and a missing text value as an empty string.
///
/// ## Citation
///
/// Kaggle. [Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic/data).
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Titanic;
///
/// let download_dir = "./titanic";
///
/// let mut dataset = Titanic::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 891);
/// assert_eq!(table.n_columns(), 12);
///
/// let numeric_features = table
///     .numeric_matrix(&["Pclass", "Age", "SibSp", "Parch", "Fare"])
///     .unwrap();
/// assert_eq!(numeric_features.shape(), &[891, 5]);
///
/// let sex = table.column("Sex").unwrap().as_string().unwrap();
/// assert_eq!(sex.len(), 891);
///
/// let survived = table.column(Titanic::TARGET).unwrap().as_numeric().unwrap();
/// assert_eq!(survived.len(), 891);
///
/// let age = table.column("Age").unwrap().as_numeric().unwrap();
/// assert_eq!(age.len(), 891);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("Age") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 30.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 891);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 891);
/// ```
#[derive(Debug)]
pub struct Titanic {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Titanic {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; 10] = [
        "Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "Survived";

    /// Create a new Titanic instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `Titanic` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        Titanic {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Titanic dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            TITANIC_FILENAME,
            TITANIC_DATASET_NAME,
            Some(TITANIC_SHA256),
            |temp_path| {
                download_to_with_retries(TITANIC_DATA_URL, temp_path, None, DOWNLOAD_RETRIES)?;
                Ok(temp_path.join(TITANIC_FILENAME))
            },
        )?;

        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut passenger_id = Vec::new();
        let mut survived = Vec::new();
        let mut pclass = Vec::new();
        let mut name = Vec::new();
        let mut sex = Vec::new();
        let mut age = Vec::new();
        let mut sib_sp = Vec::new();
        let mut parch = Vec::new();
        let mut ticket = Vec::new();
        let mut fare = Vec::new();
        let mut cabin = Vec::new();
        let mut embarked = Vec::new();

        for result in rdr.deserialize::<TitanicRecord>().skip(1) {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(TITANIC_DATASET_NAME, e))?;

            // Missing numeric fields (`None`) become `NaN`.
            passenger_id.push(record.passenger_id.unwrap_or(f64::NAN));
            survived.push(record.survived.unwrap_or(f64::NAN));
            pclass.push(record.pclass.unwrap_or(f64::NAN));
            name.push(record.name);
            sex.push(record.sex);
            age.push(record.age.unwrap_or(f64::NAN));
            sib_sp.push(record.sib_sp.unwrap_or(f64::NAN));
            parch.push(record.parch.unwrap_or(f64::NAN));
            ticket.push(record.ticket);
            fare.push(record.fare.unwrap_or(f64::NAN));
            cabin.push(record.cabin);
            embarked.push(record.embarked);
        }

        Table::new(
            TITANIC_DATASET_NAME,
            vec![
                Column::new(
                    "PassengerId",
                    ColumnData::Numeric(Array1::from_vec(passenger_id)),
                ),
                Column::new(
                    Self::TARGET,
                    ColumnData::Numeric(Array1::from_vec(survived)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[0],
                    ColumnData::Numeric(Array1::from_vec(pclass)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[1],
                    ColumnData::String(Array1::from_vec(name)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[2],
                    ColumnData::String(Array1::from_vec(sex)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[3],
                    ColumnData::Numeric(Array1::from_vec(age)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[4],
                    ColumnData::Numeric(Array1::from_vec(sib_sp)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[5],
                    ColumnData::Numeric(Array1::from_vec(parch)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[6],
                    ColumnData::String(Array1::from_vec(ticket)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[7],
                    ColumnData::Numeric(Array1::from_vec(fare)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[8],
                    ColumnData::String(Array1::from_vec(cabin)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[9],
                    ColumnData::String(Array1::from_vec(embarked)),
                ),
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

impl_ml_dataset!(Titanic, "titanic");
