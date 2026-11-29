//! Forest Cover Type dataset.
//!
//! Each sample describes a 30 x 30 meter cell in the Roosevelt National Forest.
//! The task is to predict the forest cover type from 54 map features.
//! There are 7 cover types.
//!
//! **Columns (55):**
//!
//! | Name                                        | Type      | Description                                                            |
//! |---------------------------------------------|-----------|------------------------------------------------------------------------|
//! | `Elevation`                                 | `Numeric` | elevation in meters                                                    |
//! | `Aspect`                                    | `Numeric` | aspect in azimuth degrees                                              |
//! | `Slope`                                     | `Numeric` | slope in degrees                                                       |
//! | `Horizontal_Distance_To_Hydrology`          | `Numeric` | horizontal distance to the nearest surface water                       |
//! | `Vertical_Distance_To_Hydrology`            | `Numeric` | vertical distance to the nearest surface water, which can be negative  |
//! | `Horizontal_Distance_To_Roadways`           | `Numeric` | horizontal distance to the nearest roadway                             |
//! | `Hillshade_9am`                             | `Numeric` | hillshade index at 9am, in `0..=255`                                   |
//! | `Hillshade_Noon`                            | `Numeric` | hillshade index at noon, in `0..=255`                                  |
//! | `Hillshade_3pm`                             | `Numeric` | hillshade index at 3pm, in `0..=255`                                   |
//! | `Horizontal_Distance_To_Fire_Points`        | `Numeric` | horizontal distance to the nearest wildfire ignition point             |
//! | `Wilderness_Area_0` to `Wilderness_Area_3`  | `Numeric` | one-hot block of 4 columns for the wilderness area, exactly 1 column holds `1.0` |
//! | `Soil_Type_0` to `Soil_Type_39`             | `Numeric` | one-hot block of 40 columns for the soil type, exactly 1 column holds `1.0` |
//! | `Cover_Type`                                | `Integer` | the forest cover type, one of `1`-`7`                                  |
//!
//! The source designates the 54 cartographic columns as the inputs
//! ([`Covtype::FEATURE_NAMES`](crate::Covtype::FEATURE_NAMES)) and `Cover_Type` as the label
//! ([`Covtype::TARGET`](crate::Covtype::TARGET)).
//!
//! The 54 feature columns encode 12 logical attributes. 10 of them are
//! quantitative, and 2 of them are categorical. The source ships the 2
//! categorical attributes **one-hot expanded**, so each one-hot block sums to
//! `1` per row.
//!
//! The `Cover_Type` codes run from `1` to `7`.
//! [`Covtype::CLASS_NAMES`](crate::Covtype::CLASS_NAMES) names each class:
//!
//! - `1` = Spruce/Fir
//! - `2` = Lodgepole Pine
//! - `3` = Ponderosa Pine
//! - `4` = Cottonwood/Willow
//! - `5` = Aspen
//! - `6` = Douglas-fir
//! - `7` = Krummholz
//!
//! **Samples:** 581,012 total
//! **Application:** Multi-class classification / forest cover type prediction
//!
//! **Source:** UCI Machine Learning Repository.
//! <https://archive.ics.uci.edu/dataset/31/covertype>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries, gunzip};
use ndarray::Array1;
use std::fs::File;

/// The URL for the Forest Cover Type dataset.
///
/// The URL does not include a filename. The loader names the file `covtype.data.gz`.
///
/// # Citation
///
/// J. A. Blackard and D. J. Dean. "Covertype," UCI Machine Learning Repository,
/// \[Online\]. Available: <https://doi.org/10.24432/C50K5N>
const COVTYPE_DATA_URL: &str = "https://ndownloader.figshare.com/files/5976039";

/// The filename for the downloaded gzip archive inside the temp directory.
const COVTYPE_GZ_FILENAME: &str = "covtype.data.gz";

/// The name of the final cached (decompressed) Cover Type dataset file.
const COVTYPE_FILENAME: &str = "covtype.csv";

/// The SHA-256 hash of the **decompressed** Cover Type dataset file (`covtype.csv`).
///
/// This hash covers the uncompressed comma-separated data, not the downloaded
/// `covtype.data.gz`, because the cached file is the decompressed one.
const COVTYPE_SHA256: &str = "0a9371cef7c964b5475d6053cc3e0894a5aa6f65ad1ed3ecb01c45aa96217945";

/// The name of the dataset
const COVTYPE_DATASET_NAME: &str = "covtype";

/// The number of cartographic features per sample.
const N_FEATURES: usize = 54;

/// The number of columns per CSV record (54 features and 1 cover-type label).
const N_COLUMNS: usize = N_FEATURES + 1;

/// The number of cover-type classes.
const N_CLASSES: usize = 7;

/// The expected number of samples, used only to pre-allocate the parse buffers.
const N_SAMPLES: usize = 581_012;

/// Loader for the Forest Cover Type dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::covtype)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// The dataset has 581,012 samples from the Roosevelt National Forest in northern Colorado. Each
/// sample describes a cell of 30 x 30 meters. The 54 features include 10 numeric measurements and
/// 2 groups of one-hot columns. The measurements cover elevation, slope, distances to water,
/// roads, and fire points, and hillshade. The groups contain 4 `Wilderness_Area` columns and 40
/// `Soil_Type` columns. The target is the forest cover type (`1` through `7`).
///
/// ## Columns
///
/// | Name                                       | Type      | Description                                                           |
/// | ------------------------------------------ | --------- | --------------------------------------------------------------------- |
/// | `Elevation`                                | `Numeric` | elevation in meters                                                   |
/// | `Aspect`                                   | `Numeric` | aspect in azimuth degrees                                             |
/// | `Slope`                                    | `Numeric` | slope in degrees                                                      |
/// | `Horizontal_Distance_To_Hydrology`         | `Numeric` | horizontal distance to the nearest surface water                      |
/// | `Vertical_Distance_To_Hydrology`           | `Numeric` | vertical distance to the nearest surface water, which can be negative |
/// | `Horizontal_Distance_To_Roadways`          | `Numeric` | horizontal distance to the nearest roadway                            |
/// | `Hillshade_9am`                            | `Numeric` | hillshade index at 9 a.m., from `0` to `255`                          |
/// | `Hillshade_Noon`                           | `Numeric` | hillshade index at noon, in `0..=255`                                 |
/// | `Hillshade_3pm`                            | `Numeric` | hillshade index at 3 p.m., from `0` to `255`                          |
/// | `Horizontal_Distance_To_Fire_Points`       | `Numeric` | horizontal distance to the nearest wildfire ignition point            |
/// | `Wilderness_Area_0` to `Wilderness_Area_3` | `Numeric` | 4 indicator columns for the wilderness area                           |
/// | `Soil_Type_0` to `Soil_Type_39`            | `Numeric` | 40 indicator columns for the soil type                                |
/// | `Cover_Type`                               | `Integer` | forest cover type code from `1` to `7`                                |
///
/// [`Self::FEATURE_NAMES`] lists the 54 inputs. [`Self::TARGET`] names the forest cover type.
///
/// ## Features
///
/// The 54 feature columns encode 12 attributes. 10 are numeric measurements, and 2 are
/// categorical attributes. The wilderness and soil groups each use 1 indicator column per
/// category. In each row, `1.0` marks the active category, and `0.0` marks the other categories.
/// Each group sums to `1.0`.
///
/// ## Target
///
/// The target code ranges from `1` to `7`. [`Self::CLASS_NAMES`] lists the classes in code order.
///
/// | Code | Forest cover type |
/// | ---- | ----------------- |
/// | 1    | Spruce/Fir        |
/// | 2    | Lodgepole Pine    |
/// | 3    | Ponderosa Pine    |
/// | 4    | Cottonwood/Willow |
/// | 5    | Aspen             |
/// | 6    | Douglas-fir       |
/// | 7    | Krummholz         |
///
/// See the [source dataset](https://archive.ics.uci.edu/dataset/31/covertype).
///
/// ## Citation
///
/// Blackard, J. A., and Dean, D. J. Covertype. UCI Machine Learning Repository.
/// <https://doi.org/10.24432/C50K5N>
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::Covtype;
///
/// let download_dir = "./covtype"; // The loader creates the directory if necessary.
///
/// let mut dataset = Covtype::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 581012);
/// assert_eq!(table.n_columns(), 55);
///
/// let features = table.numeric_matrix(&Covtype::FEATURE_NAMES).unwrap();
/// assert_eq!(features.shape(), &[581012, 54]);
///
/// let elevation = table.column("Elevation").unwrap().as_numeric().unwrap();
/// assert_eq!(elevation.len(), 581012);
///
/// let cover_type = table.column(Covtype::TARGET).unwrap().as_integer().unwrap();
/// assert_eq!(cover_type.len(), 581012);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("Elevation") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 2596.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 581012);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 581012);
/// ```
#[derive(Debug)]
pub struct Covtype {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl Covtype {
    /// The columns the source designates as the model inputs, in source order.
    ///
    /// The first 10 names are the quantitative attributes. The next 4 are the
    /// one-hot `Wilderness_Area` block. The last 40 are the one-hot `Soil_Type`
    /// block.
    pub const FEATURE_NAMES: [&'static str; N_FEATURES] = [
        "Elevation",
        "Aspect",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Hillshade_9am",
        "Hillshade_Noon",
        "Hillshade_3pm",
        "Horizontal_Distance_To_Fire_Points",
        "Wilderness_Area_0",
        "Wilderness_Area_1",
        "Wilderness_Area_2",
        "Wilderness_Area_3",
        "Soil_Type_0",
        "Soil_Type_1",
        "Soil_Type_2",
        "Soil_Type_3",
        "Soil_Type_4",
        "Soil_Type_5",
        "Soil_Type_6",
        "Soil_Type_7",
        "Soil_Type_8",
        "Soil_Type_9",
        "Soil_Type_10",
        "Soil_Type_11",
        "Soil_Type_12",
        "Soil_Type_13",
        "Soil_Type_14",
        "Soil_Type_15",
        "Soil_Type_16",
        "Soil_Type_17",
        "Soil_Type_18",
        "Soil_Type_19",
        "Soil_Type_20",
        "Soil_Type_21",
        "Soil_Type_22",
        "Soil_Type_23",
        "Soil_Type_24",
        "Soil_Type_25",
        "Soil_Type_26",
        "Soil_Type_27",
        "Soil_Type_28",
        "Soil_Type_29",
        "Soil_Type_30",
        "Soil_Type_31",
        "Soil_Type_32",
        "Soil_Type_33",
        "Soil_Type_34",
        "Soil_Type_35",
        "Soil_Type_36",
        "Soil_Type_37",
        "Soil_Type_38",
        "Soil_Type_39",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "Cover_Type";

    /// The name of each cover-type class.
    ///
    /// The source numbers the classes from `1`, so a code of `3` names
    /// `CLASS_NAMES[2]`, which is `"Ponderosa Pine"`. Subtract `1` from the code
    /// to index this array. The order is the one the source defines.
    ///
    /// # Examples
    ///
    /// ```
    /// use dataset_ml::Covtype;
    ///
    /// assert_eq!(Covtype::CLASS_NAMES[0], "Spruce/Fir");
    /// assert_eq!(Covtype::CLASS_NAMES[6], "Krummholz");
    /// ```
    pub const CLASS_NAMES: [&'static str; N_CLASSES] = [
        "Spruce/Fir",
        "Lodgepole Pine",
        "Ponderosa Pine",
        "Cottonwood/Willow",
        "Aspen",
        "Douglas-fir",
        "Krummholz",
    ];

    /// Create a new Covtype instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `Covtype` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        Covtype {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Forest Cover Type dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        // Download the gzip-compressed `covtype.data.gz` file, then decompress it
        // into the plain comma-separated `covtype.csv` file.
        let file_path = acquire_dataset(
            dir,
            COVTYPE_FILENAME,
            COVTYPE_DATASET_NAME,
            Some(COVTYPE_SHA256),
            |temp_path| {
                download_to_with_retries(
                    COVTYPE_DATA_URL,
                    temp_path,
                    Some(COVTYPE_GZ_FILENAME),
                    DOWNLOAD_RETRIES,
                )?;
                let gz_path = temp_path.join(COVTYPE_GZ_FILENAME);
                let csv_path = temp_path.join(COVTYPE_FILENAME);
                gunzip(&gz_path, &csv_path)?;
                Ok(csv_path)
            },
        )?;

        // `covtype.data` is a headerless comma-separated file: every line is a
        // record of 54 cartographic features followed by the cover-type label.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        // Pre-allocate for the known sample count. Parsing still works for any
        // actual row count.
        let mut feature_columns: Vec<Vec<f64>> = (0..N_FEATURES)
            .map(|_| Vec::with_capacity(N_SAMPLES))
            .collect();
        let mut labels = Vec::with_capacity(N_SAMPLES);

        for (idx, result) in rdr.records().enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(COVTYPE_DATASET_NAME, e))?;
            let line_num = idx + 1; // Count records from 1.

            if record.len() != N_COLUMNS {
                return Err(DatasetError::invalid_column_count(
                    COVTYPE_DATASET_NAME,
                    N_COLUMNS,
                    record.len(),
                    line_num,
                ));
            }

            for (col, field) in record.iter().take(N_FEATURES).enumerate() {
                let value: f64 = field.trim().parse().map_err(|e| {
                    DatasetError::parse_failed(
                        COVTYPE_DATASET_NAME,
                        &format!("feature_{}", col),
                        line_num,
                        e,
                    )
                })?;
                feature_columns[col].push(value);
            }

            let raw_label = record[N_FEATURES].trim();
            let label: u8 = raw_label.parse().map_err(|e| {
                DatasetError::parse_failed(COVTYPE_DATASET_NAME, "Cover_Type", line_num, e)
            })?;
            if !(1..=N_CLASSES as u8).contains(&label) {
                return Err(DatasetError::invalid_value(
                    COVTYPE_DATASET_NAME,
                    "Cover_Type",
                    raw_label,
                    line_num,
                ));
            }
            labels.push(i64::from(label));
        }

        let mut columns = Vec::with_capacity(N_COLUMNS);
        for (name, values) in Self::FEATURE_NAMES.into_iter().zip(feature_columns) {
            columns.push(Column::new(
                name,
                ColumnData::Numeric(Array1::from_vec(values)),
            ));
        }
        columns.push(Column::new(
            Self::TARGET,
            ColumnData::Integer(Array1::from_vec(labels)),
        ));

        Table::new(COVTYPE_DATASET_NAME, columns)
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
    pub fn take_data(&mut self) -> Result<Table, DatasetError> {
        self.dataset.load()?;
        Ok(self
            .dataset
            .take()
            .expect("data is present after a successful load"))
    }
}

impl_ml_dataset!(Covtype, "covtype");
