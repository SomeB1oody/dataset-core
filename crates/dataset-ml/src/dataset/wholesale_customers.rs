//! Wholesale Customers dataset.
//!
//! The records show annual spending for 440 clients of a Portuguese wholesale distributor.
//! Each record has spending in 6 product categories, the sales channel, and the region.
//! The dataset has no target column.
//! Use spending to group clients, then compare the groups by channel and region.
//!
//! **Columns (8):**
//!
//! | Name               | Type      | Description                   |
//! |--------------------|-----------|---------------------------------|
//! | `Channel`          | `Numeric` | `1` = Horeca (hotel, restaurant, or cafe), `2` = Retail |
//! | `Region`           | `Numeric` | `1` = Lisbon, `2` = Oporto, `3` = other |
//! | `Fresh`            | `Numeric` | annual spending on fresh products |
//! | `Milk`             | `Numeric` | annual spending on milk products |
//! | `Grocery`          | `Numeric` | annual spending on grocery products |
//! | `Frozen`           | `Numeric` | annual spending on frozen products |
//! | `Detergents_Paper` | `Numeric` | annual spending on detergents and paper |
//! | `Delicassen`       | `Numeric` | annual spending on delicatessen products |
//!
//! `Channel` and `Region` are categorical codes, stored as `Numeric`. The other
//! 6 columns are the annual spending on that product category, in monetary
//! units. The source has no label column. The 8 columns above are the
//! model inputs ([`WholesaleCustomers::COLUMN_NAMES`](crate::WholesaleCustomers::COLUMN_NAMES)).
//!
//! **Samples:** 440
//! **Application:** Clustering / customer segmentation
//!
//! **Missing values:** none.
//!
//! | Column | Code | Clients |
//! |--------|------|---------|
//! | `Channel` | `1` | 298 |
//! | `Channel` | `2` | 142 |
//! | `Region` | `1` | 77 |
//! | `Region` | `2` | 47 |
//! | `Region` | `3` | 316 |
//!
//! **Source:** UCI Machine Learning Repository
//! <https://doi.org/10.24432/C5030X>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use std::fs::File;

/// The URL for the Wholesale Customers dataset.
///
/// # Citation
///
/// Cardoso, M. (2013). Wholesale customers \[Dataset\]. UCI Machine Learning
/// Repository. <https://doi.org/10.24432/C5030X>
const WHOLESALE_DATA_URL: &str = "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv";

/// The name of the cached Wholesale Customers dataset file.
const WHOLESALE_FILENAME: &str = "wholesale_customers.csv";

/// The SHA-256 hash of the cached Wholesale Customers dataset file.
const WHOLESALE_SHA256: &str = "c3d018c643565b85cee733c4a2ac76dd76e080e857cb23f0ccfcc2e15a6c17ef";

/// The name of the dataset.
const WHOLESALE_DATASET_NAME: &str = "wholesale_customers";

/// Number of samples.
const N_SAMPLES: usize = 440;

/// Number of feature columns.
const N_FEATURES: usize = 8;

/// Loader for the Wholesale Customers dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::wholesale_customers)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset records annual spending in 6 product categories for 440 clients of a Portuguese
/// wholesale distributor. It also records each client's sales channel and region. The loader
/// leaves the choice of target to the caller. Use spending to group clients, then compare the
/// groups by `Channel` and `Region`.
///
/// ## Columns
///
/// | Name | Type | Description |
/// | --- | --- | --- |
/// | `Channel` | `Numeric` | `1` = Horeca (hotel, restaurant, or cafe), `2` = Retail |
/// | `Region` | `Numeric` | `1` = Lisbon, `2` = Oporto, `3` = other |
/// | `Fresh` | `Numeric` | annual spending on fresh products |
/// | `Milk` | `Numeric` | annual spending on milk products |
/// | `Grocery` | `Numeric` | annual spending on grocery products |
/// | `Frozen` | `Numeric` | annual spending on frozen products |
/// | `Detergents_Paper` | `Numeric` | annual spending on detergents and paper |
/// | `Delicassen` | `Numeric` | annual spending on delicatessen products |
///
/// [`Self::COLUMN_NAMES`] lists the columns in table order. The source records spending in whole
/// monetary units. The loader stores all 8 columns as `Numeric`. The table has no missing values.
///
/// `Channel` and `Region` identify categories. Cluster on the 6 spending columns and use the 2
/// categories to compare the results. The spending columns have long right tails. `Fresh` ranges
/// from 3 to 112,151 monetary units, with a mean of about 12,000. Consider a log transform or
/// min-max scaling before a distance-based method.
///
/// UCI lists `Region` as the target. This loader includes `Region` in `COLUMN_NAMES`.
///
/// ## Category Counts
///
/// | Column | Code | Meaning | Clients |
/// | --- | --- | --- | --- |
/// | `Channel` | 1 | Horeca | 298 |
/// | `Channel` | 2 | Retail | 142 |
/// | `Region` | 1 | Lisbon | 77 |
/// | `Region` | 2 | Oporto | 47 |
/// | `Region` | 3 | Other region | 316 |
///
/// ## Citation
///
/// Cardoso, M. (2013).
/// [Wholesale Customers](https://doi.org/10.24432/C5030X), UCI Machine Learning Repository.
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::WholesaleCustomers;
///
/// let download_dir = "./wholesale_customers";
///
/// let mut dataset = WholesaleCustomers::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 440);
/// assert_eq!(table.n_columns(), 8);
///
/// let features = table.numeric_matrix(&WholesaleCustomers::COLUMN_NAMES).unwrap();
/// assert_eq!(features.shape(), &[440, 8]);
///
/// let fresh = table.column("Fresh").unwrap().as_numeric().unwrap();
/// assert_eq!(fresh.len(), 440);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("Fresh") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = values[0].ln();
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 440);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 440);
/// ```
#[derive(Debug)]
pub struct WholesaleCustomers {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl WholesaleCustomers {
    /// The column names, in the order the source lists them.
    ///
    /// A column index of `4` names `COLUMN_NAMES[4]`, which is `"Grocery"`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dataset_ml::WholesaleCustomers;
    ///
    /// assert_eq!(WholesaleCustomers::COLUMN_NAMES[0], "Channel");
    /// assert_eq!(WholesaleCustomers::COLUMN_NAMES[7], "Delicassen");
    /// ```
    pub const COLUMN_NAMES: [&'static str; N_FEATURES] = [
        "Channel",
        "Region",
        "Fresh",
        "Milk",
        "Grocery",
        "Frozen",
        "Detergents_Paper",
        "Delicassen",
    ];

    /// Create a new WholesaleCustomers instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `WholesaleCustomers` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        WholesaleCustomers {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Wholesale Customers dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            WHOLESALE_FILENAME,
            WHOLESALE_DATASET_NAME,
            Some(WHOLESALE_SHA256),
            |temp_path| {
                download_to_with_retries(
                    WHOLESALE_DATA_URL,
                    temp_path,
                    Some(WHOLESALE_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                Ok(temp_path.join(WHOLESALE_FILENAME))
            },
        )?;

        // The source is comma-separated with a header row and CRLF line endings.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new()
            .delimiter(b',')
            .has_headers(true)
            .from_reader(file);

        let mut values: Vec<Vec<f64>> = (0..N_FEATURES)
            .map(|_| Vec::with_capacity(N_SAMPLES))
            .collect();

        for (idx, result) in rdr.records().enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(WHOLESALE_DATASET_NAME, e))?;
            let line_num = idx + 2; // Count records from 1 and include the header.

            // Skip blank lines, such as a trailing newline at the end of the file.
            if record.iter().all(|f| f.is_empty()) {
                continue;
            }

            if record.len() != N_FEATURES {
                return Err(DatasetError::invalid_column_count(
                    WHOLESALE_DATASET_NAME,
                    N_FEATURES,
                    record.len(),
                    line_num,
                ));
            }

            for (col, name) in Self::COLUMN_NAMES.iter().enumerate() {
                let value: f64 = record[col].trim().parse().map_err(|e| {
                    DatasetError::parse_failed(WHOLESALE_DATASET_NAME, name, line_num, e)
                })?;
                values[col].push(value);
            }
        }

        let columns = Self::COLUMN_NAMES
            .iter()
            .copied()
            .zip(values)
            .map(|(name, column)| Column::new(name, ColumnData::Numeric(Array1::from_vec(column))))
            .collect();

        Table::new(WHOLESALE_DATASET_NAME, columns)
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

impl_ml_dataset!(WholesaleCustomers, "wholesale_customers");
