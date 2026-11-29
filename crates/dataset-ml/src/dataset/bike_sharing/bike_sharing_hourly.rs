//! Bike Sharing dataset, hourly subset (`hour.csv`).
//!
//! Each record gives Capital Bikeshare rental counts for 1 hour.
//! The data covers Washington, D.C., in 2011 and 2012.
//!
//! **Columns (16):**
//!
//! | Name         | Type      | Description                     |
//! |--------------|-----------|----------------------------------|
//! | `dteday`     | `String`  | calendar date as `YYYY-MM-DD`, from `2011-01-01` to `2012-12-31` |
//! | `season`     | `Numeric` | `1` = winter, `2` = spring, `3` = summer, `4` = fall |
//! | `yr`         | `Numeric` | `0` = 2011, `1` = 2012          |
//! | `mnth`       | `Numeric` | month, `1` to `12`              |
//! | `hr`         | `Numeric` | hour, `0` to `23`               |
//! | `holiday`    | `Numeric` | `1` on a holiday, else `0`      |
//! | `weekday`    | `Numeric` | `0` = Sunday to `6` = Saturday  |
//! | `workingday` | `Numeric` | `1` on a day that is neither a weekend nor a holiday, else `0` |
//! | `weathersit` | `Numeric` | `1` = clear, `2` = mist, `3` = light rain or snow, `4` = heavy rain or snow |
//! | `temp`       | `Numeric` | normalized air temperature |
//! | `atemp`      | `Numeric` | normalized apparent temperature |
//! | `hum`        | `Numeric` | humidity, divided by 100        |
//! | `windspeed`  | `Numeric` | wind speed, divided by 67       |
//! | `casual`     | `Numeric` | rentals by users without a membership |
//! | `registered` | `Numeric` | rentals by members              |
//! | `cnt`        | `Numeric` | total rentals, the sum of `casual` and `registered` |
//!
//! [`BikeSharingHourly::FEATURE_NAMES`](crate::BikeSharingHourly::FEATURE_NAMES) lists the input columns.
//! [`BikeSharingHourly::TARGET_NAMES`](crate::BikeSharingHourly::TARGET_NAMES) lists the 3 rental counts.
//!
//! **Samples:** 17,379
//! **Application:** Regression / hourly demand forecasting
//!
//! The source has gaps between some consecutive hours. A date appears once for each hour in the data.
//! The `weathersit` code `4` occurs in 3 records.
//! To predict `cnt`, leave `casual` and `registered` out of the feature matrix.
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5W894>

use super::{acquire_bike_csv, parse_bike_data};
use crate::table::Table;
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError};

/// The name of the file inside the archive that this loader uses.
const BIKE_HOURLY_SOURCE_FILENAME: &str = "hour.csv";

/// The name of the final cached hourly Bike Sharing dataset file.
const BIKE_HOURLY_FILENAME: &str = "bike_sharing_hourly.csv";

/// The SHA-256 hash of the cached hourly Bike Sharing dataset file (`hour.csv`).
const BIKE_HOURLY_SHA256: &str = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f";

/// The name of the dataset.
const BIKE_HOURLY_DATASET_NAME: &str = "bike_sharing_hourly";

/// Number of samples in the hourly subset.
const N_SAMPLES: usize = 17_379;

/// Number of features per sample.
const N_FEATURES: usize = 12;

/// Number of target columns.
const N_TARGETS: usize = 3;

/// Loader for the hourly Bike Sharing dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::bike_sharing::bike_sharing_hourly)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The hourly subset holds 1 record per recorded hour for Capital Bikeshare in Washington, D.C.,
/// in 2011 and 2012. Each record combines rental counts with calendar fields and weather readings.
/// The task is to predict hourly rental counts. Each record includes its date, and the rows are in
/// chronological order. Use this order to split the data by time.
///
/// ## Columns
///
/// | Name         | Type      | Description                                                                 |
/// | ------------ | --------- | --------------------------------------------------------------------------- |
/// | `dteday`     | `String`  | calendar date as `YYYY-MM-DD`, from `2011-01-01` to `2012-12-31`            |
/// | `season`     | `Numeric` | `1` = winter, `2` = spring, `3` = summer, `4` = fall                        |
/// | `yr`         | `Numeric` | `0` = 2011, `1` = 2012                                                      |
/// | `mnth`       | `Numeric` | month, `1` to `12`                                                          |
/// | `hr`         | `Numeric` | hour, `0` to `23`                                                           |
/// | `holiday`    | `Numeric` | `1` on a holiday, else `0`                                                  |
/// | `weekday`    | `Numeric` | `0` = Sunday to `6` = Saturday                                              |
/// | `workingday` | `Numeric` | `1` on a day that is neither a weekend nor a holiday, else `0`              |
/// | `weathersit` | `Numeric` | `1` = clear, `2` = mist, `3` = light rain or snow, `4` = heavy rain or snow |
/// | `temp`       | `Numeric` | normalized air temperature                                              |
/// | `atemp`      | `Numeric` | normalized apparent temperature                                  |
/// | `hum`        | `Numeric` | relative humidity divided by 100                                            |
/// | `windspeed`  | `Numeric` | wind speed divided by 67                                                    |
/// | `casual`     | `Numeric` | rentals by users without a membership                                       |
/// | `registered` | `Numeric` | rentals by members                                                          |
/// | `cnt`        | `Numeric` | total rentals, the sum of `casual` and `registered`                         |
///
/// [`Self::FEATURE_NAMES`] lists the 12 weather and calendar inputs.
/// [`Self::TARGET_NAMES`] lists the 3 rental counts.
///
/// ## Dates
///
/// The subset covers 17,379 of the 17,544 hours in 2011 and 2012. The source omits hours with no
/// rentals. Some consecutive rows span more than 1 hour. Each `dteday` value repeats for the
/// recorded hours of that date.
///
/// Use `dteday` for the exact calendar date. The `yr` and `mnth` columns only give the year and month.
///
/// ## Features
///
/// The source scales `temp`, `atemp`, `hum`, and `windspeed` to the range 0 to 1.
/// The loader keeps the source values. Weather code `4` appears in 3 records.
///
/// The `season` labels in the table follow the dates and the UCI dataset page. The archive's
/// `Readme.txt` starts its list with spring. In the data, season `1` runs from December 21 to March 20.
///
/// ## Targets
///
/// The 3 rental counts support multi-output regression. For a single target, use `cnt`.
/// Each `cnt` value equals `casual` plus `registered`. Exclude those 2 columns from the inputs when
/// you predict `cnt`.
///
/// ## Missing Values
///
/// The dataset has no missing values.
///
/// See the [source dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).
///
/// ## Citation
///
/// Fanaee-T, H. (2013). Bike Sharing. UCI Machine Learning Repository.
/// <https://doi.org/10.24432/C5W894>
///
/// Fanaee-T, H., and Gama, J. (2013). "Event labeling combining ensemble detectors and background
/// knowledge." *Progress in Artificial Intelligence*, 2, 113-127.
/// <https://doi.org/10.1007/s13748-013-0040-3>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::BikeSharingHourly;
///
/// let download_dir = "./bike_sharing";
///
/// let mut dataset = BikeSharingHourly::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 17379);
/// assert_eq!(table.n_columns(), 16);
///
/// let features = table.numeric_matrix(&BikeSharingHourly::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[17379, 12]);
///
/// let cnt = table.column("cnt").unwrap().as_numeric().unwrap();
/// assert_eq!(cnt.len(), 17379);
///
/// let dates = table.column("dteday").unwrap().as_string().unwrap();
/// assert_eq!(dates[0], "2011-01-01");
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("temp") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] *= 41.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 17379);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 17379);
/// ```
#[derive(Debug)]
pub struct BikeSharingHourly {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl BikeSharingHourly {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "season",
        "yr",
        "mnth",
        "hr",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
    ];

    /// The columns the source designates as the labels, in source order.
    pub const TARGET_NAMES: [&'static str; N_TARGETS] = ["casual", "registered", "cnt"];

    /// Create a new BikeSharingHourly instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `BikeSharingHourly` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        BikeSharingHourly {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the hourly Bike Sharing dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_bike_csv(
            dir,
            BIKE_HOURLY_FILENAME,
            BIKE_HOURLY_DATASET_NAME,
            BIKE_HOURLY_SHA256,
            BIKE_HOURLY_SOURCE_FILENAME,
        )?;

        parse_bike_data(
            BIKE_HOURLY_DATASET_NAME,
            &file_path,
            &Self::FEATURE_NAMES,
            N_SAMPLES,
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
    /// The method also returns this error if archive extraction fails.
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
    /// The method also returns this error if archive extraction fails.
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
    /// The method also returns this error if archive extraction fails.
    pub fn take_data(&mut self) -> Result<Table, DatasetError> {
        self.dataset.load()?;
        Ok(self
            .dataset
            .take()
            .expect("data is present after a successful load"))
    }
}

impl_ml_dataset!(BikeSharingHourly, "bike_sharing_hourly");
