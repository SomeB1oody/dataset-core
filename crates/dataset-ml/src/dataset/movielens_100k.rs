//! MovieLens 100K dataset.
//!
//! The dataset holds 100,000 ratings from 943 users for 1,682 movies.
//! The GroupLens Research Project collected them from September 1997 to April 1998.
//! Each user rated at least 20 movies.
//! Use this dataset to predict ratings or recommend movies that users have not rated.
//!
//! Each record describes a rating.
//!
//! **Columns (4):**
//!
//! | Name        | Type      | Description                     |
//! |-------------|-----------|-----------------------------------|
//! | `user_id`   | `Integer` | the user who gave the rating, `1` to `943` |
//! | `item_id`   | `Integer` | the movie the rating is about, `1` to `1682` |
//! | `rating`    | `Integer` | whole stars, `1` to `5`         |
//! | `timestamp` | `Integer` | the moment of the rating, in Unix seconds |
//!
//! The source designates `rating` as the label ([`MovieLens100k::TARGET`](crate::MovieLens100k::TARGET)).
//!
//! **Samples:** 100,000 ratings
//! **Application:** Recommendation / collaborative filtering
//!
//! **Missing values:** None. The log contains only the ratings that users gave.
//! A matrix with all 943 users and 1,682 movies would be 93.7% empty.
//!
//! The loader reads `u.data` from the ZIP archive and keeps the source row order.
//! The archive also contains movie details, user details, and prepared splits.
//! Sort by `timestamp` for a split by time. The timestamps cover 1997-09-20 to 1998-04-22 in UTC.
//!
//! | Rating | Count |
//! |--------|-------|
//! | `1` | 6,110 |
//! | `2` | 11,370 |
//! | `3` | 27,145 |
//! | `4` | 34,174 |
//! | `5` | 21,201 |
//!
//! GroupLens sets separate terms for the dataset. For the terms and required citation, see the
//! [source README](https://files.grouplens.org/datasets/movielens/ml-100k/README).
//!
//! **Source:** GroupLens Research, University of Minnesota
//! <https://grouplens.org/datasets/movielens/100k/>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries, unzip};
use ndarray::Array1;
use std::fs::File;

/// The URL for the MovieLens 100K dataset (the ZIP archive).
///
/// # Citation
///
/// Harper, F. M. & Konstan, J. A. (2015). "The MovieLens Datasets: History and
/// Context." *ACM Transactions on Interactive Intelligent Systems*, 5(4),
/// Article 19. <https://doi.org/10.1145/2827872>
const MOVIELENS_DATA_URL: &str = "https://files.grouplens.org/datasets/movielens/ml-100k.zip";

/// The filename used for the downloaded ZIP archive inside the temp directory.
const MOVIELENS_ZIP_FILENAME: &str = "ml-100k.zip";

/// The path of the rating log inside the archive.
const MOVIELENS_SOURCE_PATH: &str = "ml-100k/u.data";

/// The name of the cached MovieLens 100K rating log.
const MOVIELENS_FILENAME: &str = "movielens_100k_ratings.tsv";

/// The SHA-256 hash of the cached rating log (`u.data`).
const MOVIELENS_SHA256: &str = "06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490";

/// The name of the dataset.
const MOVIELENS_DATASET_NAME: &str = "movielens_100k";

/// Number of ratings in the log.
const N_SAMPLES: usize = 100_000;

/// Number of fields per record.
const N_COLUMNS: usize = 4;

/// Loader for the MovieLens 100K dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::movielens_100k)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// MovieLens 100K holds 100,000 ratings that 943 users gave to 1,682 movies on the MovieLens
/// website. GroupLens collected the ratings from September 19, 1997, through April 22, 1998. Every
/// user rated at least 20 movies and supplied complete demographic information. Typical tasks
/// include predicting ratings and recommending movies that a user has yet to rate.
///
/// Each sample represents 1 rating. [`crate::MlDataset::n_samples`] returns 100,000. Use
/// [`MovieLens100k::N_USERS`] and [`MovieLens100k::N_ITEMS`] for the user and movie counts.
///
/// ## Columns
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `user_id` | `Integer` | the user who gave the rating, `1` to `943` |
/// | `item_id` | `Integer` | the movie the rating is about, `1` to `1682` |
/// | `rating` | `Integer` | whole stars, `1` to `5` |
/// | `timestamp` | `Integer` | the moment of the rating, in Unix seconds |
///
/// [`MovieLens100k::TARGET`] names the rating column.
/// User and movie identifiers start at 1. Subtract 1 from each identifier to get the
/// corresponding matrix index.
/// Every user and movie identifier occurs in the log. Each user and movie pair identifies an
/// individual rating.
///
/// ## Ratings
///
/// | Rating | Count |
/// |--------|-------|
/// | `1` | 6,110 |
/// | `2` | 11,370 |
/// | `3` | 27,145 |
/// | `4` | 34,174 |
/// | `5` | 21,201 |
///
/// The mean rating rounds to 3.53. Use the mean as a baseline prediction.
/// A matrix with all 943 users and 1,682 movies has 1,586,126 possible ratings. About 93.7% of
/// those entries are empty.
///
/// ## Record Order
///
/// The loader keeps the source row order. Sort by `timestamp` before you make a split by time.
/// The Unix timestamps range from `874724710` to `893286638`, corresponding to 1997-09-20 through
/// 1998-04-22 UTC.
///
/// ## Source Files
///
/// The loader reads the ratings file `u.data` from the ZIP archive.
/// The archive also contains movie details (`u.item`), user details (`u.user`), and 5 prepared
/// training and test splits.
///
/// ## Usage License
///
/// GroupLens sets the [dataset usage terms](https://files.grouplens.org/datasets/movielens/ml-100k/README).
/// The terms require acknowledgement in publications and permission for redistribution or
/// commercial use.
/// Use of the data must avoid implying endorsement by the University of Minnesota or GroupLens.
///
/// ## Citation
///
/// F. M. Harper and J. A. Konstan (2015). "The MovieLens Datasets: History and Context."
/// *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19.
/// <https://doi.org/10.1145/2827872>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::MovieLens100k;
///
/// let download_dir = "./movielens_100k";
///
/// let mut dataset = MovieLens100k::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 100_000);
/// assert_eq!(table.n_columns(), 4);
///
/// let users = table.column("user_id").unwrap().as_integer().unwrap();
/// let items = table.column("item_id").unwrap().as_integer().unwrap();
/// let ratings = table.column(MovieLens100k::TARGET).unwrap().as_integer().unwrap();
/// let timestamps = table.column("timestamp").unwrap().as_integer().unwrap();
/// assert_eq!(timestamps.len(), 100_000);
///
/// let mut matrix = vec![0i64; MovieLens100k::N_USERS * MovieLens100k::N_ITEMS];
/// for i in 0..ratings.len() {
///     let row = users[i] as usize - 1;
///     let col = items[i] as usize - 1;
///     matrix[row * MovieLens100k::N_ITEMS + col] = ratings[i];
/// }
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut(MovieLens100k::TARGET) {
///         if let dataset_ml::ColumnData::Integer(values) = column.data_mut() {
///             values[0] = 5;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 100_000);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 100_000);
/// ```
#[derive(Debug)]
pub struct MovieLens100k {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl MovieLens100k {
    /// The number of users the log covers.
    ///
    /// User identifiers run from `1` to this value.
    pub const N_USERS: usize = 943;

    /// The number of movies the log covers.
    ///
    /// Movie identifiers run from `1` to this value.
    pub const N_ITEMS: usize = 1682;

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "rating";

    /// Create a new MovieLens100k instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `MovieLens100k` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        MovieLens100k {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the MovieLens 100K rating log.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            MOVIELENS_FILENAME,
            MOVIELENS_DATASET_NAME,
            Some(MOVIELENS_SHA256),
            |temp_path| {
                download_to_with_retries(
                    MOVIELENS_DATA_URL,
                    temp_path,
                    Some(MOVIELENS_ZIP_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                unzip(&temp_path.join(MOVIELENS_ZIP_FILENAME), temp_path)?;
                Ok(temp_path.join(MOVIELENS_SOURCE_PATH))
            },
        )?;

        // The source is tab-separated with no header row: user, item, rating,
        // timestamp.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new()
            .delimiter(b'\t')
            .has_headers(false)
            .from_reader(file);

        let mut users: Vec<i64> = Vec::with_capacity(N_SAMPLES);
        let mut items: Vec<i64> = Vec::with_capacity(N_SAMPLES);
        let mut ratings: Vec<i64> = Vec::with_capacity(N_SAMPLES);
        let mut timestamps: Vec<i64> = Vec::with_capacity(N_SAMPLES);

        for (idx, result) in rdr.records().enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(MOVIELENS_DATASET_NAME, e))?;
            let line_num = idx + 1;

            // Skip blank lines, such as a trailing newline at the end of the file.
            if record.iter().all(|f| f.is_empty()) {
                continue;
            }

            if record.len() != N_COLUMNS {
                return Err(DatasetError::invalid_column_count(
                    MOVIELENS_DATASET_NAME,
                    N_COLUMNS,
                    record.len(),
                    line_num,
                ));
            }

            let user: u16 = record[0].parse().map_err(|e| {
                DatasetError::parse_failed(MOVIELENS_DATASET_NAME, "user_id", line_num, e)
            })?;
            let item: u16 = record[1].parse().map_err(|e| {
                DatasetError::parse_failed(MOVIELENS_DATASET_NAME, "item_id", line_num, e)
            })?;
            let rating: u8 = record[2].parse().map_err(|e| {
                DatasetError::parse_failed(MOVIELENS_DATASET_NAME, "rating", line_num, e)
            })?;
            let timestamp: i64 = record[3].parse().map_err(|e| {
                DatasetError::parse_failed(MOVIELENS_DATASET_NAME, "timestamp", line_num, e)
            })?;

            if user < 1 || usize::from(user) > Self::N_USERS {
                return Err(DatasetError::invalid_value(
                    MOVIELENS_DATASET_NAME,
                    "user_id",
                    &user.to_string(),
                    line_num,
                ));
            }
            if item < 1 || usize::from(item) > Self::N_ITEMS {
                return Err(DatasetError::invalid_value(
                    MOVIELENS_DATASET_NAME,
                    "item_id",
                    &item.to_string(),
                    line_num,
                ));
            }
            if !(1..=5).contains(&rating) {
                return Err(DatasetError::invalid_value(
                    MOVIELENS_DATASET_NAME,
                    Self::TARGET,
                    &rating.to_string(),
                    line_num,
                ));
            }

            users.push(i64::from(user));
            items.push(i64::from(item));
            ratings.push(i64::from(rating));
            timestamps.push(timestamp);
        }

        Table::new(
            MOVIELENS_DATASET_NAME,
            vec![
                Column::new("user_id", ColumnData::Integer(Array1::from_vec(users))),
                Column::new("item_id", ColumnData::Integer(Array1::from_vec(items))),
                Column::new(Self::TARGET, ColumnData::Integer(Array1::from_vec(ratings))),
                Column::new(
                    "timestamp",
                    ColumnData::Integer(Array1::from_vec(timestamps)),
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

impl_ml_dataset!(MovieLens100k, "movielens_100k");
