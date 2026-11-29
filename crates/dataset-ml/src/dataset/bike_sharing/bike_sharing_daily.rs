//! Bike Sharing dataset, daily subset (`day.csv`).
//!
//! Each record contains Capital Bikeshare rental counts for 1 day.
//! The data covers Washington, D.C., in 2011 and 2012.
//!
//! **Columns (15):**
//!
//! | Name         | Type      | Description                     |
//! |--------------|-----------|----------------------------------|
//! | `dteday`     | `String`  | calendar date as `YYYY-MM-DD`, from `2011-01-01` to `2012-12-31` |
//! | `season`     | `Numeric` | `1` = winter, `2` = spring, `3` = summer, `4` = fall |
//! | `yr`         | `Numeric` | `0` = 2011, `1` = 2012          |
//! | `mnth`       | `Numeric` | month, `1` to `12`              |
//! | `holiday`    | `Numeric` | `1` on a holiday, else `0`      |
//! | `weekday`    | `Numeric` | `0` = Sunday to `6` = Saturday  |
//! | `workingday` | `Numeric` | `1` on a day that is neither a weekend nor a holiday, else `0` |
//! | `weathersit` | `Numeric` | `1` = clear, `2` = mist, `3` = light rain or snow |
//! | `temp`       | `Numeric` | normalized air temperature |
//! | `atemp`      | `Numeric` | normalized apparent temperature |
//! | `hum`        | `Numeric` | humidity, divided by 100        |
//! | `windspeed`  | `Numeric` | wind speed, divided by 67       |
//! | `casual`     | `Numeric` | rentals by users without a membership |
//! | `registered` | `Numeric` | rentals by members              |
//! | `cnt`        | `Numeric` | total rentals, the sum of `casual` and `registered` |
//!
//! [`BikeSharingDaily::FEATURE_NAMES`](crate::BikeSharingDaily::FEATURE_NAMES) lists the input columns.
//! [`BikeSharingDaily::TARGET_NAMES`](crate::BikeSharingDaily::TARGET_NAMES) lists the 3 rental counts.
//!
//! **Samples:** 731
//! **Application:** Regression / daily demand forecasting
//!
//! The rows cover all 731 days in chronological order. Each date appears once.
//! The normalized weather measurements are daily means.
//! To predict `cnt`, leave `casual` and `registered` out of the feature matrix.
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5W894>

use super::{acquire_bike_csv, parse_bike_data};
use crate::table::Table;
use crate::traits::impl_ml_dataset;
use dataset_core::{Dataset, DatasetError};

/// The name of the file inside the archive that this loader uses.
const BIKE_DAILY_SOURCE_FILENAME: &str = "day.csv";

/// The name of the final cached daily Bike Sharing dataset file.
const BIKE_DAILY_FILENAME: &str = "bike_sharing_daily.csv";

/// The SHA-256 hash of the cached daily Bike Sharing dataset file (`day.csv`).
const BIKE_DAILY_SHA256: &str = "a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be";

/// The name of the dataset.
const BIKE_DAILY_DATASET_NAME: &str = "bike_sharing_daily";

/// Number of samples in the daily subset.
const N_SAMPLES: usize = 731;

/// Number of features per sample.
const N_FEATURES: usize = 11;

/// Number of target columns.
const N_TARGETS: usize = 3;

/// Loader for the daily Bike Sharing dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::bike_sharing::bike_sharing_daily)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The daily subset holds 1 record per day in 2011 and 2012 for Capital Bikeshare in Washington,
/// D.C. It summarizes the same rental log as
/// [`BikeSharingHourly`](super::bike_sharing_hourly::BikeSharingHourly). Each daily count is the
/// sum of that day's hourly counts. Each daily weather value is a daily mean. The task is to
/// predict daily rental counts. The consecutive dates support a split by time.
///
/// ## Columns
///
/// | Name         | Type      | Description                                                      |
/// | ------------ | --------- | ---------------------------------------------------------------- |
/// | `dteday`     | `String`  | calendar date as `YYYY-MM-DD`, from `2011-01-01` to `2012-12-31` |
/// | `season`     | `Numeric` | `1` = winter, `2` = spring, `3` = summer, `4` = fall             |
/// | `yr`         | `Numeric` | `0` = 2011, `1` = 2012                                           |
/// | `mnth`       | `Numeric` | month, `1` to `12`                                               |
/// | `holiday`    | `Numeric` | `1` on a holiday, else `0`                                       |
/// | `weekday`    | `Numeric` | `0` = Sunday to `6` = Saturday                                   |
/// | `workingday` | `Numeric` | `1` on a day that is neither a weekend nor a holiday, else `0`   |
/// | `weathersit` | `Numeric` | `1` = clear, `2` = mist, `3` = light rain or snow                |
/// | `temp`       | `Numeric` | normalized air temperature                                   |
/// | `atemp`      | `Numeric` | normalized apparent temperature                       |
/// | `hum`        | `Numeric` | relative humidity divided by 100                                 |
/// | `windspeed`  | `Numeric` | wind speed divided by 67                                         |
/// | `casual`     | `Numeric` | rentals by users without a membership                            |
/// | `registered` | `Numeric` | rentals by members                                               |
/// | `cnt`        | `Numeric` | total rentals, the sum of `casual` and `registered`              |
///
/// [`Self::FEATURE_NAMES`] lists the 11 weather and calendar inputs.
/// [`Self::TARGET_NAMES`] lists the 3 rental counts. The hourly subset also has an `hr` column.
///
/// ## Dates
///
/// The subset covers all 731 days in chronological order. Each `dteday` value appears once.
///
/// ## Features
///
/// The source scales `temp`, `atemp`, `hum`, and `windspeed` to the range 0 to 1.
/// These values are the daily means of the hourly measurements. The loader keeps the source values.
///
/// The daily subset uses weather codes `1` through `3`. The hourly subset also uses `4` for heavy
/// rain or snow. Its 3 records with that code fall on `2011-01-26`, `2012-01-09`, and `2012-01-21`.
/// The daily weather codes for those dates are `3`, `2`, and `2`.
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
/// use dataset_ml::BikeSharingDaily;
///
/// let download_dir = "./bike_sharing";
///
/// let mut dataset = BikeSharingDaily::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 731);
/// assert_eq!(table.n_columns(), 15);
///
/// let features = table.numeric_matrix(&BikeSharingDaily::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[731, 11]);
///
/// let cnt = table.column("cnt").unwrap().as_numeric().unwrap();
/// assert_eq!(cnt.len(), 731);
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
/// assert_eq!(owned.n_samples(), 731);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 731);
/// ```
#[derive(Debug)]
pub struct BikeSharingDaily {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl BikeSharingDaily {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "season",
        "yr",
        "mnth",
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

    /// Create a new BikeSharingDaily instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `BikeSharingDaily` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        BikeSharingDaily {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the daily Bike Sharing dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_bike_csv(
            dir,
            BIKE_DAILY_FILENAME,
            BIKE_DAILY_DATASET_NAME,
            BIKE_DAILY_SHA256,
            BIKE_DAILY_SOURCE_FILENAME,
        )?;

        parse_bike_data(
            BIKE_DAILY_DATASET_NAME,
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

impl_ml_dataset!(BikeSharingDaily, "bike_sharing_daily");
