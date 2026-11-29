//! KDD Cup 1999 network-intrusion dataset.
//!
//! Each record describes 1 network connection with 41 features.
//! Each label identifies normal traffic or 1 of 22 attack types.
//!
//! The loader supports 2 partitions.
//!
//! - [`Kddcup99::new`](crate::Kddcup99::new) selects the 10% subset (494,021 samples).
//! - [`Kddcup99::new_full`](crate::Kddcup99::new_full) selects the full set (4,898,431 samples).
//!
//! Both partitions have the same 42 columns and 23 connection classes.
//!
//! **Columns (42):**
//!
//! | Name | Type | Description |
//! |------|------|-------------|
//! | `duration` | `Numeric` | length of the connection in seconds |
//! | `protocol_type` | `String` | `tcp`, `udp`, or `icmp` |
//! | `service` | `String` | destination service, such as `http` or `smtp` |
//! | `flag` | `String` | connection status flag, such as `SF`, `S0`, or `REJ` |
//! | `src_bytes` | `Numeric` | bytes sent from the source to the destination |
//! | `dst_bytes` | `Numeric` | bytes sent from the destination to the source |
//! | `land` | `Numeric` | `1` if the source and destination address and port are equal |
//! | `wrong_fragment` | `Numeric` | number of wrong fragments |
//! | `urgent` | `Numeric` | number of urgent packets |
//! | `hot` | `Numeric` | number of hot indicators |
//! | `num_failed_logins` | `Numeric` | number of failed login attempts |
//! | `logged_in` | `Numeric` | `1` if the login succeeded |
//! | `num_compromised` | `Numeric` | number of compromised conditions |
//! | `root_shell` | `Numeric` | `1` if the connection obtained a root shell |
//! | `su_attempted` | `Numeric` | `1` if the connection attempted the `su root` command |
//! | `num_root` | `Numeric` | number of root accesses |
//! | `num_file_creations` | `Numeric` | number of file creation operations |
//! | `num_shells` | `Numeric` | number of shell prompts |
//! | `num_access_files` | `Numeric` | number of operations on access control files |
//! | `num_outbound_cmds` | `Numeric` | number of outbound commands in an FTP session |
//! | `is_host_login` | `Numeric` | `1` if the login belongs to the host list |
//! | `is_guest_login` | `Numeric` | `1` if the login is a guest login |
//! | `count` | `Numeric` | connections to the same host in the past 2 seconds |
//! | `srv_count` | `Numeric` | connections to the same service in the past 2 seconds |
//! | `serror_rate` | `Numeric` | fraction of those connections with a SYN error |
//! | `srv_serror_rate` | `Numeric` | fraction of the same-service connections with a SYN error |
//! | `rerror_rate` | `Numeric` | fraction of those connections with a REJ error |
//! | `srv_rerror_rate` | `Numeric` | fraction of the same-service connections with a REJ error |
//! | `same_srv_rate` | `Numeric` | fraction of those connections to the same service |
//! | `diff_srv_rate` | `Numeric` | fraction of those connections to a different service |
//! | `srv_diff_host_rate` | `Numeric` | fraction of the same-service connections to a different host |
//! | `dst_host_count` | `Numeric` | connections to the same destination host |
//! | `dst_host_srv_count` | `Numeric` | connections to the same destination host and service |
//! | `dst_host_same_srv_rate` | `Numeric` | fraction of the destination-host connections to the same service |
//! | `dst_host_diff_srv_rate` | `Numeric` | fraction of the destination-host connections to a different service |
//! | `dst_host_same_src_port_rate` | `Numeric` | fraction of the destination-host connections from the same source port |
//! | `dst_host_srv_diff_host_rate` | `Numeric` | fraction of the same-service connections to a different host |
//! | `dst_host_serror_rate` | `Numeric` | fraction of the destination-host connections with a SYN error |
//! | `dst_host_srv_serror_rate` | `Numeric` | fraction of the same-service connections with a SYN error |
//! | `dst_host_rerror_rate` | `Numeric` | fraction of the destination-host connections with a REJ error |
//! | `dst_host_srv_rerror_rate` | `Numeric` | fraction of the same-service connections with a REJ error |
//! | `label` | `String` | connection class, with the trailing period, such as `normal.` |
//!
//! The source designates the 41 connection features as the inputs
//! ([`Kddcup99::FEATURE_NAMES`](crate::Kddcup99::FEATURE_NAMES)) and `label` as the label ([`Kddcup99::TARGET`](crate::Kddcup99::TARGET)).
//!
//! **Samples:** 494,021 (10% subset, default) or 4,898,431 (full set)
//! **Application:** Multi-class classification / network-intrusion detection
//!
//! **Missing values:** none.
//!
//! **Source:** UCI KDD Archive.
//! The gzip files are `kddcup.data_10_percent.gz` and `kddcup.data.gz`.
//! <https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html>
//!
//! **Note on size:** the full set is large. Its decompressed source file is about
//! 743 MB. The parsed table takes several gigabytes of memory. Loading it with
//! [`Kddcup99::new_full`](crate::Kddcup99::new_full) takes noticeable time and
//! memory. The default 10% subset is about 10 times smaller.

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries, gunzip};
use ndarray::Array1;
use std::fs::File;

/// Which KDD Cup 1999 partition to load.
///
/// Each partition has its own source URL, hash, and cache filename.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kddcup99Subset {
    /// The 10% subset (494,021 samples).
    Percent10,
    /// The full set (4,898,431 samples).
    Full,
}

impl Kddcup99Subset {
    /// URL of the gzip file on Figshare.
    const fn url(self) -> &'static str {
        match self {
            Kddcup99Subset::Percent10 => "https://ndownloader.figshare.com/files/5976042",
            Kddcup99Subset::Full => "https://ndownloader.figshare.com/files/5976045",
        }
    }

    /// The name used for the downloaded gzip archive inside the temp directory.
    const fn gz_filename(self) -> &'static str {
        match self {
            Kddcup99Subset::Percent10 => "kddcup99_10_percent.data.gz",
            Kddcup99Subset::Full => "kddcup99.data.gz",
        }
    }

    /// The name of the final cached (decompressed) dataset file. It is distinct
    /// for each variant, so the 10% subset and the full set never collide in one
    /// directory.
    const fn filename(self) -> &'static str {
        match self {
            Kddcup99Subset::Percent10 => "kddcup99_10_percent.csv",
            Kddcup99Subset::Full => "kddcup99.csv",
        }
    }

    /// The SHA-256 hash of the **decompressed** dataset file (not the `.gz`,
    /// because the cached file is the decompressed one).
    const fn sha256(self) -> &'static str {
        match self {
            Kddcup99Subset::Percent10 => {
                "f8c8267ebcd9c0ed1fd7d6277fe5bfff8732e9b7db8e61b873542b2a534b6f9a"
            }
            Kddcup99Subset::Full => {
                "3ec2301a9a5d81b40937ba155b4713a77b60e85b89f0423257e58d566aa979fb"
            }
        }
    }

    /// The expected number of samples, used only to pre-allocate the parse buffers.
    const fn n_samples(self) -> usize {
        match self {
            Kddcup99Subset::Percent10 => 494_021,
            Kddcup99Subset::Full => 4_898_431,
        }
    }
}

/// The name of the dataset.
const KDDCUP99_DATASET_NAME: &str = "kddcup99";

/// The number of categorical columns (`protocol_type`, `service`, `flag`).
const N_STRING_FEATURES: usize = 3;

/// The number of numeric columns.
const N_NUMERIC_FEATURES: usize = 38;

/// The number of columns per CSV record (41 features + 1 label).
const N_COLUMNS: usize = N_STRING_FEATURES + N_NUMERIC_FEATURES + 1;

/// The categorical columns, as `(source column index, name)`.
const STRING_COLUMNS: [(usize, &str); N_STRING_FEATURES] =
    [(1, "protocol_type"), (2, "service"), (3, "flag")];

/// The number of feature columns (3 string features and 38 numeric features).
const N_FEATURES: usize = N_STRING_FEATURES + N_NUMERIC_FEATURES;

/// The 0-based source-column index of the label.
const LABEL_COLUMN: usize = 41;

/// The numeric columns, as `(source column index, name)`. These are every column
/// except the 3 categorical ones (indices 1, 2, 3) and the label (index 41).
const NUMERIC_COLUMNS: [(usize, &str); N_NUMERIC_FEATURES] = [
    (0, "duration"),
    (4, "src_bytes"),
    (5, "dst_bytes"),
    (6, "land"),
    (7, "wrong_fragment"),
    (8, "urgent"),
    (9, "hot"),
    (10, "num_failed_logins"),
    (11, "logged_in"),
    (12, "num_compromised"),
    (13, "root_shell"),
    (14, "su_attempted"),
    (15, "num_root"),
    (16, "num_file_creations"),
    (17, "num_shells"),
    (18, "num_access_files"),
    (19, "num_outbound_cmds"),
    (20, "is_host_login"),
    (21, "is_guest_login"),
    (22, "count"),
    (23, "srv_count"),
    (24, "serror_rate"),
    (25, "srv_serror_rate"),
    (26, "rerror_rate"),
    (27, "srv_rerror_rate"),
    (28, "same_srv_rate"),
    (29, "diff_srv_rate"),
    (30, "srv_diff_host_rate"),
    (31, "dst_host_count"),
    (32, "dst_host_srv_count"),
    (33, "dst_host_same_srv_rate"),
    (34, "dst_host_diff_srv_rate"),
    (35, "dst_host_same_src_port_rate"),
    (36, "dst_host_srv_diff_host_rate"),
    (37, "dst_host_serror_rate"),
    (38, "dst_host_srv_serror_rate"),
    (39, "dst_host_rerror_rate"),
    (40, "dst_host_srv_rerror_rate"),
];

/// Loader for the KDD Cup 1999 dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::kddcup99)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset comes from the DARPA 1998 intrusion detection evaluation. Each sample is a network
/// connection with 41 features. The source labels a connection `normal.` or gives 1 of 22 attack
/// types. The 4 attack categories are denial of service, remote to local, user to root, and
/// probing.
///
/// ## Columns
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `duration` | `Numeric` | length of the connection in seconds |
/// | `protocol_type` | `String` | `tcp`, `udp`, or `icmp` |
/// | `service` | `String` | destination service, such as `http` or `smtp` |
/// | `flag` | `String` | connection status flag, such as `SF`, `S0`, or `REJ` |
/// | `src_bytes` | `Numeric` | bytes sent from the source to the destination |
/// | `dst_bytes` | `Numeric` | bytes sent from the destination to the source |
/// | `land` | `Numeric` | `1` if the source and destination address and port are equal |
/// | `wrong_fragment` | `Numeric` | number of wrong fragments |
/// | `urgent` | `Numeric` | number of urgent packets |
/// | `hot` | `Numeric` | number of hot indicators |
/// | `num_failed_logins` | `Numeric` | number of failed login attempts |
/// | `logged_in` | `Numeric` | `1` if the login succeeded |
/// | `num_compromised` | `Numeric` | number of compromised conditions |
/// | `root_shell` | `Numeric` | `1` if the connection obtained a root shell |
/// | `su_attempted` | `Numeric` | `1` if the connection attempted the `su root` command |
/// | `num_root` | `Numeric` | number of root accesses |
/// | `num_file_creations` | `Numeric` | number of file creation operations |
/// | `num_shells` | `Numeric` | number of shell prompts |
/// | `num_access_files` | `Numeric` | number of operations on access control files |
/// | `num_outbound_cmds` | `Numeric` | number of outbound commands in an FTP session |
/// | `is_host_login` | `Numeric` | `1` if the login belongs to the host list |
/// | `is_guest_login` | `Numeric` | `1` if the login is a guest login |
/// | `count` | `Numeric` | connections to the same host in the past 2 seconds |
/// | `srv_count` | `Numeric` | connections to the same service in the past 2 seconds |
/// | `serror_rate` | `Numeric` | fraction of those connections with a SYN error |
/// | `srv_serror_rate` | `Numeric` | fraction of the same-service connections with a SYN error |
/// | `rerror_rate` | `Numeric` | fraction of those connections with a REJ error |
/// | `srv_rerror_rate` | `Numeric` | fraction of the same-service connections with a REJ error |
/// | `same_srv_rate` | `Numeric` | fraction of those connections to the same service |
/// | `diff_srv_rate` | `Numeric` | fraction of those connections to a different service |
/// | `srv_diff_host_rate` | `Numeric` | fraction of the same-service connections to a different host |
/// | `dst_host_count` | `Numeric` | connections to the same destination host |
/// | `dst_host_srv_count` | `Numeric` | connections to the same destination host and service |
/// | `dst_host_same_srv_rate` | `Numeric` | fraction of the destination-host connections to the same service |
/// | `dst_host_diff_srv_rate` | `Numeric` | fraction of the destination-host connections to a different service |
/// | `dst_host_same_src_port_rate` | `Numeric` | fraction of the destination-host connections from the same source port |
/// | `dst_host_srv_diff_host_rate` | `Numeric` | fraction of the same-service connections to a different host |
/// | `dst_host_serror_rate` | `Numeric` | fraction of the destination-host connections with a SYN error |
/// | `dst_host_srv_serror_rate` | `Numeric` | fraction of the same-service connections with a SYN error |
/// | `dst_host_rerror_rate` | `Numeric` | fraction of the destination-host connections with a REJ error |
/// | `dst_host_srv_rerror_rate` | `Numeric` | fraction of the same-service connections with a REJ error |
/// | `label` | `String` | connection class, with the trailing period, such as `normal.` |
///
/// [`Kddcup99::FEATURE_NAMES`] names the 41 connection features. [`Kddcup99::TARGET`] names the
/// `class` label.
/// The loader keeps the source column order and preserves the final period in each label.
/// The dataset has 23 labels and no missing values.
///
/// ## Subsets
///
/// - [`Kddcup99::new`] selects the 10% subset, which has 494,021 samples.
/// - [`Kddcup99::new_full`] selects the full dataset, which has 4,898,431 samples.
///
/// The decompressed full dataset is about 743 MB. The parsed table uses several gigabytes of
/// memory.
///
/// ## Citation
///
/// "KDD Cup 1999 Data." UCI KDD Archive, 1999.
/// <https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Kddcup99;
///
/// let download_dir = "./kddcup99"; // The loader creates the directory if necessary.
///
/// let mut dataset = Kddcup99::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 494021);
/// assert_eq!(table.n_columns(), 42);
///
/// let protocol_type = table.column("protocol_type").unwrap().as_string().unwrap();
/// assert_eq!(protocol_type.len(), 494021);
///
/// let duration = table.column("duration").unwrap().as_numeric().unwrap();
/// assert_eq!(duration.len(), 494021);
/// let label = table.column(Kddcup99::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(label.len(), 494021);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("duration") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 0.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 494021);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 494021);
/// ```
#[derive(Debug)]
pub struct Kddcup99 {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Kddcup99 {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "duration",
        "protocol_type",
        "service",
        "flag",
        "src_bytes",
        "dst_bytes",
        "land",
        "wrong_fragment",
        "urgent",
        "hot",
        "num_failed_logins",
        "logged_in",
        "num_compromised",
        "root_shell",
        "su_attempted",
        "num_root",
        "num_file_creations",
        "num_shells",
        "num_access_files",
        "num_outbound_cmds",
        "is_host_login",
        "is_guest_login",
        "count",
        "srv_count",
        "serror_rate",
        "srv_serror_rate",
        "rerror_rate",
        "srv_rerror_rate",
        "same_srv_rate",
        "diff_srv_rate",
        "srv_diff_host_rate",
        "dst_host_count",
        "dst_host_srv_count",
        "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate",
        "dst_host_serror_rate",
        "dst_host_srv_serror_rate",
        "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "label";

    /// Create a loader for the 494,021 samples in the 10% subset.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - A loader with an empty cache.
    pub fn new(storage_dir: &str) -> Self {
        Self::with_subset(storage_dir, Kddcup99Subset::Percent10)
    }

    /// Create a loader for the 4,898,431 samples in the full set.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - A loader with an empty cache.
    ///
    /// # Performance
    ///
    /// The decompressed file uses about 743 MB of disk space.
    /// The table uses several gigabytes of memory.
    pub fn new_full(storage_dir: &str) -> Self {
        Self::with_subset(storage_dir, Kddcup99Subset::Full)
    }

    /// Create a loader for the selected source partition.
    fn with_subset(storage_dir: &str, subset: Kddcup99Subset) -> Self {
        Kddcup99 {
            dataset: Dataset::new(storage_dir, move |dir| Self::load_data(dir, subset)),
        }
    }

    /// Get and parse the chosen KDD Cup 1999 partition.
    fn load_data(dir: &str, subset: Kddcup99Subset) -> Result<Table, DatasetError> {
        let gz_filename = subset.gz_filename();
        let filename = subset.filename();

        // The closure downloads the gzip-compressed source and decompresses
        // it into the plain comma-separated cached file.
        let file_path = acquire_dataset(
            dir,
            filename,
            KDDCUP99_DATASET_NAME,
            Some(subset.sha256()),
            |temp_path| {
                download_to_with_retries(
                    subset.url(),
                    temp_path,
                    Some(gz_filename),
                    DOWNLOAD_RETRIES,
                )?;
                let gz_path = temp_path.join(gz_filename);
                let csv_path = temp_path.join(filename);
                gunzip(&gz_path, &csv_path)?;
                Ok(csv_path)
            },
        )?;

        // The CSV file has no header. Read text and numeric fields by position.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        // The code pre-allocates the buffers for the known sample count to avoid
        // repeated growth. Parsing still works for any actual row count.
        let n_expected = subset.n_samples();
        let mut string_values: Vec<Vec<String>> = STRING_COLUMNS
            .iter()
            .map(|_| Vec::with_capacity(n_expected))
            .collect();
        let mut numeric_values: Vec<Vec<f64>> = NUMERIC_COLUMNS
            .iter()
            .map(|_| Vec::with_capacity(n_expected))
            .collect();
        let mut labels: Vec<String> = Vec::with_capacity(n_expected);

        for (idx, result) in rdr.records().enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(KDDCUP99_DATASET_NAME, e))?;
            let line_num = idx + 1; // Count records from 1.

            if record.len() != N_COLUMNS {
                return Err(DatasetError::invalid_column_count(
                    KDDCUP99_DATASET_NAME,
                    N_COLUMNS,
                    record.len(),
                    line_num,
                ));
            }

            // Categorical columns.
            for (values, &(col, _name)) in string_values.iter_mut().zip(STRING_COLUMNS.iter()) {
                values.push(record[col].trim().to_string());
            }

            // Numeric columns.
            for (values, &(col, name)) in numeric_values.iter_mut().zip(NUMERIC_COLUMNS.iter()) {
                let value: f64 = record[col].trim().parse().map_err(|e| {
                    DatasetError::parse_failed(KDDCUP99_DATASET_NAME, name, line_num, e)
                })?;
                values.push(value);
            }

            // Label: kept verbatim (including the trailing period).
            let raw_label = record[LABEL_COLUMN].trim();
            if raw_label.is_empty() {
                return Err(DatasetError::invalid_value(
                    KDDCUP99_DATASET_NAME,
                    "label",
                    raw_label,
                    line_num,
                ));
            }
            labels.push(raw_label.to_string());
        }

        // Each entry keeps its source column index. The sort then restores the
        // source column order.
        let mut columns: Vec<(usize, Column)> = Vec::with_capacity(N_COLUMNS);
        for (values, &(col, name)) in string_values.into_iter().zip(STRING_COLUMNS.iter()) {
            columns.push((
                col,
                Column::new(name, ColumnData::String(Array1::from_vec(values))),
            ));
        }
        for (values, &(col, name)) in numeric_values.into_iter().zip(NUMERIC_COLUMNS.iter()) {
            columns.push((
                col,
                Column::new(name, ColumnData::Numeric(Array1::from_vec(values))),
            ));
        }
        columns.push((
            LABEL_COLUMN,
            Column::new(Self::TARGET, ColumnData::String(Array1::from_vec(labels))),
        ));
        columns.sort_by_key(|entry| entry.0);

        Table::new(
            KDDCUP99_DATASET_NAME,
            columns.into_iter().map(|(_, column)| column).collect(),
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
    /// The method also returns this error if decompression fails.
    ///
    /// # Performance
    ///
    /// The full dataset takes several gigabytes of memory to load.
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
    /// The method also returns this error if decompression fails.
    ///
    /// # Performance
    ///
    /// The full dataset takes several gigabytes of memory to load.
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
    /// The method also returns this error if decompression fails.
    ///
    /// # Performance
    ///
    /// The full dataset takes several gigabytes of memory to load.
    pub fn take_data(&mut self) -> Result<Table, DatasetError> {
        self.dataset.load()?;
        Ok(self
            .dataset
            .take()
            .expect("data is present after a successful load"))
    }
}

impl_ml_dataset!(Kddcup99, "kddcup99");
