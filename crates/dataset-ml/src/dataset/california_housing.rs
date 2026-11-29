//! California Housing dataset.
//!
//! The 1990 U.S. census supplies the housing data for California block groups.
//! The loader uses `housing.csv` as the source. It calculates 8 features per block group.
//! The target is the median house value.
//!
//! **Columns (9):**
//!
//! | Name          | Type      | Description                                                     |
//! |---------------|-----------|---------------------------------------------------------------------|
//! | `MedInc`      | `Numeric` | median income in the block group, in tens of thousands of USD   |
//! | `HouseAge`    | `Numeric` | median house age in the block group                             |
//! | `AveRooms`    | `Numeric` | average rooms per household, `total_rooms / households`          |
//! | `AveBedrms`   | `Numeric` | average bedrooms per household, `total_bedrooms / households`    |
//! | `Population`  | `Numeric` | block group population                                          |
//! | `AveOccup`    | `Numeric` | average household occupancy, `population / households`           |
//! | `Latitude`    | `Numeric` | block group latitude in degrees                                 |
//! | `Longitude`   | `Numeric` | block group longitude in degrees                                |
//! | `MedHouseVal` | `Numeric` | median house value in units of $100,000                         |
//!
//! The source designates the first 8 columns as the inputs
//! ([`CaliforniaHousing::FEATURE_NAMES`](crate::CaliforniaHousing::FEATURE_NAMES)) and `MedHouseVal` as the label
//! ([`CaliforniaHousing::TARGET`](crate::CaliforniaHousing::TARGET)).
//! The target is `median_house_value / 100000`.
//!
//! **Samples:** 20,640
//! **Application:** Regression / median house value prediction
//!
//! **Missing values:** `total_bedrooms` is empty in 207 rows.
//! The loader stores `NaN` in `AveBedrms` for those rows.
//!
//! **Source:** Pace, R. Kelley and Ronald Barry (1997), "Sparse Spatial
//! Autoregressions," *Statistics and Probability Letters*. Distributed via
//! Geron's *Hands-On Machine Learning* repository.

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use serde::Deserialize;
use std::fs::File;

/// The URL for the California Housing dataset.
///
/// # Citation
///
/// R. Kelley Pace and Ronald Barry. "Sparse Spatial Autoregressions,"
/// Statistics and Probability Letters, 33 (1997) 291-297.
const CALIFORNIA_HOUSING_DATA_URL: &str =
    "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv";

/// The name of the California Housing dataset file.
const CALIFORNIA_HOUSING_FILENAME: &str = "california_housing.csv";

/// The SHA-256 hash of the California Housing dataset file.
const CALIFORNIA_HOUSING_SHA256: &str =
    "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e";

/// The name of the dataset.
const CALIFORNIA_HOUSING_DATASET_NAME: &str = "california_housing";

/// Number of samples.
const N_SAMPLES: usize = 20_640;

/// Divisor that converts the median house value to units of $100,000.
const TARGET_SCALE: f64 = 100_000.0;

/// A California Housing record in the source column order.
#[derive(Deserialize)]
struct HousingRecord {
    /// Longitude.
    longitude: f64,
    /// Latitude.
    latitude: f64,
    /// Median house age in years.
    housing_median_age: f64,
    /// Number of rooms in the block group.
    total_rooms: f64,
    /// Number of bedrooms if the source gives it.
    total_bedrooms: Option<f64>,
    /// Number of people in the block group.
    population: f64,
    /// Number of households in the block group.
    households: f64,
    /// Median income in units of $10,000.
    median_income: f64,
    /// Median house value in dollars.
    median_house_value: f64,
    /// Final source column. The loader drops it from the table.
    #[allow(dead_code)]
    ocean_proximity: String,
}

/// Loader for the California Housing dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::california_housing)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset summarizes housing in California census block groups from the 1990 census. The
/// loader derives 8 features from the raw census columns. The target is the median house value in
/// each block group.
///
/// ## Columns
///
/// | Name          | Type      | Description                                                   |
/// | ------------- | --------- | ------------------------------------------------------------- |
/// | `MedInc`      | `Numeric` | median income in the block group, in units of $10,000         |
/// | `HouseAge`    | `Numeric` | median house age in the block group                           |
/// | `AveRooms`    | `Numeric` | average rooms per household, `total_rooms / households`       |
/// | `AveBedrms`   | `Numeric` | average bedrooms per household, `total_bedrooms / households` |
/// | `Population`  | `Numeric` | block group population                                        |
/// | `AveOccup`    | `Numeric` | average household occupancy, `population / households`        |
/// | `Latitude`    | `Numeric` | block group latitude in degrees                               |
/// | `Longitude`   | `Numeric` | block group longitude in degrees                              |
/// | `MedHouseVal` | `Numeric` | median house value in the block group, in units of $100,000   |
///
/// [`Self::FEATURE_NAMES`] lists the 8 inputs. [`Self::TARGET`] names `MedHouseVal`.
/// The loader divides the source median house value by $100,000.
///
/// ## Missing Values
///
/// The source has 207 rows without a `total_bedrooms` value. The loader puts `NaN` in `AveBedrms`
/// for those rows.
///
/// ## Citation
///
/// Pace, R. K., and Barry, R. (1997). "Sparse Spatial Autoregressions."
/// *Statistics and Probability Letters*, 33(3), 291-297. <https://doi.org/10.1016/S0167-7152(96)00140-X>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::CaliforniaHousing;
///
/// let download_dir = "./california_housing";
///
/// let mut dataset = CaliforniaHousing::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 20640);
/// assert_eq!(table.n_columns(), 9);
///
/// let features = table.numeric_matrix(&CaliforniaHousing::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[20640, 8]);
///
/// let target = table.column(CaliforniaHousing::TARGET).unwrap().as_numeric().unwrap();
/// assert_eq!(target.len(), 20640);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("MedInc") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 5.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 20640);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 20640);
/// ```
#[derive(Debug)]
pub struct CaliforniaHousing {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl CaliforniaHousing {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; 8] = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "MedHouseVal";

    /// Create a new CaliforniaHousing instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `CaliforniaHousing` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        CaliforniaHousing {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the California Housing dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            CALIFORNIA_HOUSING_FILENAME,
            CALIFORNIA_HOUSING_DATASET_NAME,
            Some(CALIFORNIA_HOUSING_SHA256),
            |temp_path| {
                download_to_with_retries(
                    CALIFORNIA_HOUSING_DATA_URL,
                    temp_path,
                    Some(CALIFORNIA_HOUSING_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(CALIFORNIA_HOUSING_FILENAME))
            },
        )?;

        // The csv crate deserializes into the struct. The file has a header row,
        // so the loader skips it.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut med_inc = Vec::with_capacity(N_SAMPLES);
        let mut house_age = Vec::with_capacity(N_SAMPLES);
        let mut ave_rooms = Vec::with_capacity(N_SAMPLES);
        let mut ave_bedrms = Vec::with_capacity(N_SAMPLES);
        let mut population_column = Vec::with_capacity(N_SAMPLES);
        let mut ave_occup = Vec::with_capacity(N_SAMPLES);
        let mut latitude_column = Vec::with_capacity(N_SAMPLES);
        let mut longitude_column = Vec::with_capacity(N_SAMPLES);
        let mut med_house_val = Vec::with_capacity(N_SAMPLES);

        for result in rdr.deserialize::<HousingRecord>().skip(1) {
            let HousingRecord {
                longitude,
                latitude,
                housing_median_age,
                total_rooms,
                total_bedrooms,
                population,
                households,
                median_income,
                median_house_value,
                ocean_proximity: _,
            } = result
                .map_err(|e| DatasetError::csv_read_error(CALIFORNIA_HOUSING_DATASET_NAME, e))?;

            // `households >= 1` throughout the dataset, so the per-household
            // ratios never divide by 0. A missing `total_bedrooms` propagates
            // to `NaN` in `AveBedrms`.
            med_inc.push(median_income);
            house_age.push(housing_median_age);
            ave_rooms.push(total_rooms / households);
            ave_bedrms.push(total_bedrooms.map_or(f64::NAN, |b| b / households));
            population_column.push(population);
            ave_occup.push(population / households);
            latitude_column.push(latitude);
            longitude_column.push(longitude);

            // Convert the target to units of $100,000.
            med_house_val.push(median_house_value / TARGET_SCALE);
        }

        Table::new(
            CALIFORNIA_HOUSING_DATASET_NAME,
            vec![
                Column::new(
                    Self::FEATURE_NAMES[0],
                    ColumnData::Numeric(Array1::from_vec(med_inc)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[1],
                    ColumnData::Numeric(Array1::from_vec(house_age)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[2],
                    ColumnData::Numeric(Array1::from_vec(ave_rooms)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[3],
                    ColumnData::Numeric(Array1::from_vec(ave_bedrms)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[4],
                    ColumnData::Numeric(Array1::from_vec(population_column)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[5],
                    ColumnData::Numeric(Array1::from_vec(ave_occup)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[6],
                    ColumnData::Numeric(Array1::from_vec(latitude_column)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[7],
                    ColumnData::Numeric(Array1::from_vec(longitude_column)),
                ),
                Column::new(
                    Self::TARGET,
                    ColumnData::Numeric(Array1::from_vec(med_house_val)),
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

impl_ml_dataset!(CaliforniaHousing, "california_housing");
