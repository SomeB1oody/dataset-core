//! Boston Housing dataset.
//!
//! This dataset holds housing data for Boston suburbs, drawn from U.S.
//! Census-derived information. Researchers commonly use it as a regression
//! benchmark.
//!
//! **Columns (14):**
//!
//! | Name      | Type      | Description                                                             |
//! |-----------|-----------|---------------------------------------------------------------------------|
//! | `CRIM`    | `Numeric` | per capita crime rate by town                                           |
//! | `ZN`      | `Numeric` | proportion of residential land zoned for lots over 25,000 sq.ft.        |
//! | `INDUS`   | `Numeric` | proportion of non-retail business acres per town                        |
//! | `CHAS`    | `Numeric` | Charles River dummy variable, 1 if the tract bounds the river, else 0   |
//! | `NOX`     | `Numeric` | nitric oxides concentration in parts per 10 million                     |
//! | `RM`      | `Numeric` | average number of rooms per dwelling                                    |
//! | `AGE`     | `Numeric` | proportion of owner-occupied units built before 1940                    |
//! | `DIS`     | `Numeric` | weighted distances to 5 Boston employment centers                    |
//! | `RAD`     | `Numeric` | index of accessibility to radial highways                               |
//! | `TAX`     | `Numeric` | full-value property-tax rate per $10,000                                |
//! | `PTRATIO` | `Numeric` | pupil-teacher ratio by town                                             |
//! | `B`       | `Numeric` | 1000(Bk - 0.63)^2 where Bk is the proportion of Black residents by town |
//! | `LSTAT`   | `Numeric` | percentage of lower-status population                                   |
//! | `MEDV`    | `Numeric` | median value of owner-occupied homes in $1000s                          |
//!
//! The source designates the first 13 columns as the inputs
//! ([`BostonHousing::FEATURE_NAMES`](crate::BostonHousing::FEATURE_NAMES)) and `MEDV` as the label
//! ([`BostonHousing::TARGET`](crate::BostonHousing::TARGET)).
//!
//! **Samples:** 506
//! **Application:** Regression / housing value prediction
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5C88K>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use serde::Deserialize;
use std::fs::File;

/// The URL for the Boston Housing dataset.
const BOSTON_HOUSING_DATA_URL: &str =
    "https://github.com/selva86/datasets/raw/master/BostonHousing.csv";

/// The name of the file inside the extracted folder
const BOSTON_HOUSING_FILENAME: &str = "BostonHousing.csv";

/// The SHA-256 hash of the dataset file
const BOSTON_HOUSING_SHA256: &str =
    "ab16ba38fbbbbcc69fe930aab1293104f1442c8279c130d9eba03dd864bef675";

/// The name of the dataset
const BOSTON_HOUSING_DATASET_NAME: &str = "boston_housing";

/// Number of samples.
const N_SAMPLES: usize = 506;

/// A Boston Housing record in the source column order.
#[derive(Deserialize)]
struct BostonHousingRecord {
    /// Per capita crime rate.
    crim: f64,
    /// Share of land zoned for large residential lots.
    zn: f64,
    /// Share of non-retail business acres.
    indus: f64,
    /// Indicator for a tract on the Charles River.
    chas: f64,
    /// Nitric oxide concentration.
    nox: f64,
    /// Average number of rooms per dwelling.
    rm: f64,
    /// Share of owner-occupied units built before 1940.
    age: f64,
    /// Weighted distance to 5 employment centers.
    dis: f64,
    /// Index of access to radial highways.
    rad: f64,
    /// Property tax rate per $10,000.
    tax: f64,
    /// Pupil-to-teacher ratio.
    ptratio: f64,
    /// Source transformation of the proportion of Black residents.
    b: f64,
    /// Source percentage of residents of lower socioeconomic status.
    lstat: f64,
    /// Median owner-occupied home value in units of $1,000.
    medv: f64,
}

/// Loader for the Boston Housing dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::boston_housing)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset describes housing in the Boston area of Massachusetts. It includes information from
/// the United States Census. The regression target is the median value of owner-occupied homes.
///
/// ## Columns
///
/// | Name      | Type      | Description                                                                     |
/// | --------- | --------- | ------------------------------------------------------------------------------- |
/// | `CRIM`    | `Numeric` | per capita crime rate by town                                                   |
/// | `ZN`      | `Numeric` | proportion of residential land zoned for lots over 25,000 square feet           |
/// | `INDUS`   | `Numeric` | proportion of non-retail business acres per town                                |
/// | `CHAS`    | `Numeric` | `1` if the tract borders the Charles River, or `0`                              |
/// | `NOX`     | `Numeric` | nitrogen oxide concentration in parts per 10 million                            |
/// | `RM`      | `Numeric` | average number of rooms per dwelling                                            |
/// | `AGE`     | `Numeric` | proportion of owner-occupied units built before 1940                            |
/// | `DIS`     | `Numeric` | weighted distances to 5 employment centers in Boston                            |
/// | `RAD`     | `Numeric` | index of accessibility to radial highways                                       |
/// | `TAX`     | `Numeric` | full-value property-tax rate per $10,000                                        |
/// | `PTRATIO` | `Numeric` | pupil-teacher ratio by town                                                     |
/// | `B`       | `Numeric` | `1000 * (Bk - 0.63)^2`, where `Bk` is the proportion of Black residents by town |
/// | `LSTAT`   | `Numeric` | percentage of lower-status population                                           |
/// | `MEDV`    | `Numeric` | median value of owner-occupied homes in units of $1,000                         |
///
/// [`Self::FEATURE_NAMES`] lists the first 13 columns. [`Self::TARGET`] names `MEDV`.
///
/// ## Citation
///
/// Harrison, D., and Rubinfeld, D. L. (1978). "Hedonic housing prices and the demand for clean air."
/// *Journal of Environmental Economics and Management*, 5(1), 81-102.
/// <https://hdl.handle.net/2027.42/22636>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::BostonHousing;
///
/// let download_dir = "./boston_housing";
///
/// let mut dataset = BostonHousing::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 506);
/// assert_eq!(table.n_columns(), 14);
///
/// let features = table.numeric_matrix(&BostonHousing::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[506, 13]);
///
/// let medv = table.column(BostonHousing::TARGET).unwrap().as_numeric().unwrap();
/// assert_eq!(medv.len(), 506);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("CRIM") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 0.1;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 506);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 506);
/// ```
#[derive(Debug)]
pub struct BostonHousing {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl BostonHousing {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; 13] = [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B",
        "LSTAT",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "MEDV";

    /// Create a new BostonHousing instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `BostonHousing` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        BostonHousing {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Boston Housing dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            BOSTON_HOUSING_FILENAME,
            BOSTON_HOUSING_DATASET_NAME,
            Some(BOSTON_HOUSING_SHA256),
            |temp_path| {
                download_to_with_retries(
                    BOSTON_HOUSING_DATA_URL,
                    temp_path,
                    None,
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(BOSTON_HOUSING_FILENAME))
            },
        )?;

        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut crim = Vec::with_capacity(N_SAMPLES);
        let mut zn = Vec::with_capacity(N_SAMPLES);
        let mut indus = Vec::with_capacity(N_SAMPLES);
        let mut chas = Vec::with_capacity(N_SAMPLES);
        let mut nox = Vec::with_capacity(N_SAMPLES);
        let mut rm = Vec::with_capacity(N_SAMPLES);
        let mut age = Vec::with_capacity(N_SAMPLES);
        let mut dis = Vec::with_capacity(N_SAMPLES);
        let mut rad = Vec::with_capacity(N_SAMPLES);
        let mut tax = Vec::with_capacity(N_SAMPLES);
        let mut ptratio = Vec::with_capacity(N_SAMPLES);
        let mut b = Vec::with_capacity(N_SAMPLES);
        let mut lstat = Vec::with_capacity(N_SAMPLES);
        let mut medv = Vec::with_capacity(N_SAMPLES);

        for result in rdr.deserialize::<BostonHousingRecord>().skip(1) {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(BOSTON_HOUSING_DATASET_NAME, e))?;

            crim.push(record.crim);
            zn.push(record.zn);
            indus.push(record.indus);
            chas.push(record.chas);
            nox.push(record.nox);
            rm.push(record.rm);
            age.push(record.age);
            dis.push(record.dis);
            rad.push(record.rad);
            tax.push(record.tax);
            ptratio.push(record.ptratio);
            b.push(record.b);
            lstat.push(record.lstat);
            medv.push(record.medv);
        }

        Table::new(
            BOSTON_HOUSING_DATASET_NAME,
            vec![
                Column::new(
                    Self::FEATURE_NAMES[0],
                    ColumnData::Numeric(Array1::from_vec(crim)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[1],
                    ColumnData::Numeric(Array1::from_vec(zn)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[2],
                    ColumnData::Numeric(Array1::from_vec(indus)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[3],
                    ColumnData::Numeric(Array1::from_vec(chas)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[4],
                    ColumnData::Numeric(Array1::from_vec(nox)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[5],
                    ColumnData::Numeric(Array1::from_vec(rm)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[6],
                    ColumnData::Numeric(Array1::from_vec(age)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[7],
                    ColumnData::Numeric(Array1::from_vec(dis)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[8],
                    ColumnData::Numeric(Array1::from_vec(rad)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[9],
                    ColumnData::Numeric(Array1::from_vec(tax)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[10],
                    ColumnData::Numeric(Array1::from_vec(ptratio)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[11],
                    ColumnData::Numeric(Array1::from_vec(b)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[12],
                    ColumnData::Numeric(Array1::from_vec(lstat)),
                ),
                Column::new(Self::TARGET, ColumnData::Numeric(Array1::from_vec(medv))),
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

impl_ml_dataset!(BostonHousing, "boston_housing");
