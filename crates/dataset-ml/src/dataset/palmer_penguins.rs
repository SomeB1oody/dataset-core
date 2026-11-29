//! Palmer Penguins dataset.
//!
//! Size measurements for 3 penguin species, observed on 3 islands in
//! the Palmer Archipelago, Antarctica. The task is multi-class classification.
//! It holds both numeric and text columns, and some values are missing.
//!
//! **Columns (8):**
//!
//! | Name                | Type      | Description                        |
//! |----------------------|-----------|-------------------------------------|
//! | `species`           | `String`  | `Adelie`, `Chinstrap`, or `Gentoo`  |
//! | `island`            | `String`  | `Biscoe`, `Dream`, or `Torgersen`   |
//! | `bill_length_mm`    | `Numeric` | bill length in mm                   |
//! | `bill_depth_mm`     | `Numeric` | bill depth in mm                    |
//! | `flipper_length_mm` | `Numeric` | flipper length in mm                |
//! | `body_mass_g`       | `Numeric` | body mass in g                      |
//! | `sex`               | `String`  | `male` or `female`                  |
//! | `year`              | `Numeric` | study year: 2007, 2008, or 2009     |
//!
//! The source designates 4 measurements, `island`, and `sex` as the inputs
//! ([`PalmerPenguins::FEATURE_NAMES`](crate::PalmerPenguins::FEATURE_NAMES)) and `species` as the label
//! ([`PalmerPenguins::TARGET`](crate::PalmerPenguins::TARGET)).
//!
//! **Samples:** 344 total (152 Adelie, 68 Chinstrap, 124 Gentoo)
//! **Application:** Multi-class classification / species recognition
//!
//! **Missing values:** the source encodes them as the literal string `NA`. A
//! numeric field becomes `NaN`. A text field becomes an empty string. `species`
//! is never missing.
//!
//! **Source:** Horst AM, Hill AP, Gorman KB (2020). palmerpenguins R package.
//! <https://allisonhorst.github.io/palmerpenguins/>

use crate::DOWNLOAD_RETRIES;
use crate::table::{Column, ColumnData, Table};
use crate::traits::impl_ml_dataset;
use csv::ReaderBuilder;
use dataset_core::{Dataset, DatasetError, acquire_dataset, download_to_with_retries};
use ndarray::Array1;
use serde::Deserialize;
use std::fs::File;

/// The URL for the Palmer Penguins dataset.
///
/// # Citation
///
/// Horst AM, Hill AP, Gorman KB (2020). "palmerpenguins: Palmer Archipelago
/// (Antarctica) penguin data." R package version 0.1.0. \[Online\].
/// Available: <https://allisonhorst.github.io/palmerpenguins/>
const PENGUINS_DATA_URL: &str =
    "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv";

/// The name of the Palmer Penguins dataset file.
const PENGUINS_FILENAME: &str = "penguins.csv";

/// The SHA-256 hash of the Palmer Penguins dataset file.
const PENGUINS_SHA256: &str = "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93";

/// The name of the dataset
const PENGUINS_DATASET_NAME: &str = "palmer_penguins";

/// The 3 species the `species` column names.
const SPECIES: [&str; 3] = ["Adelie", "Chinstrap", "Gentoo"];

/// A Palmer Penguins record. The parser reads the original text of each field.
#[derive(Deserialize)]
struct PenguinRecord {
    /// Species name from the CSV file.
    species: String,
    /// Island where researchers observed the penguin.
    island: String,
    /// Bill length in millimeters.
    bill_length_mm: String,
    /// Bill depth in millimeters.
    bill_depth_mm: String,
    /// Flipper length in millimeters.
    flipper_length_mm: String,
    /// Body mass in grams.
    body_mass_g: String,
    /// Source sex value.
    sex: String,
    /// Observation year.
    year: String,
}

/// Parse a numeric cell, mapping the source's missing-value token (`NA`) and any
/// empty field to `NaN`.
fn parse_numeric(value: &str, field_name: &str, line_num: usize) -> Result<f64, DatasetError> {
    if value == "NA" || value.is_empty() {
        Ok(f64::NAN)
    } else {
        value.parse::<f64>().map_err(|_| {
            DatasetError::invalid_value(PENGUINS_DATASET_NAME, field_name, value, line_num)
        })
    }
}

/// Normalize a categorical cell. The missing-value token (`NA`) becomes an empty
/// string.
fn clean_categorical(value: String) -> String {
    if value == "NA" { String::new() } else { value }
}

/// Loader for the Palmer Penguins dataset.
///
/// The loader stores the parsed table in memory after the first successful load.
/// See the [module documentation](crate::dataset::palmer_penguins)
/// for the dataset source and column layout.
///
/// # About Dataset
///
/// Kristen Gorman and the Palmer Station Long Term Ecological Research program collected and
/// released these data. The dataset holds measurements of adult foraging penguins from 3 species,
/// Adelie, Chinstrap, and Gentoo. Researchers observed them on 3 islands in the Palmer
/// Archipelago, Antarctica: Biscoe, Dream, and Torgersen. The task is to classify the penguins by
/// species.
///
/// ## Columns
///
/// | Name | Type | Description |
/// | --- | --- | --- |
/// | `species` | `String` | `Adelie`, `Chinstrap`, or `Gentoo` |
/// | `island` | `String` | `Biscoe`, `Dream`, or `Torgersen` |
/// | `bill_length_mm` | `Numeric` | bill length in mm |
/// | `bill_depth_mm` | `Numeric` | bill depth in mm |
/// | `flipper_length_mm` | `Numeric` | flipper length in mm |
/// | `body_mass_g` | `Numeric` | body mass in g |
/// | `sex` | `String` | `male` or `female` |
/// | `year` | `Numeric` | study year: 2007, 2008, or 2009 |
///
/// [`Self::FEATURE_NAMES`] lists 4 measurements, `island`, and `sex` as inputs. [`Self::TARGET`]
/// gives the `species` label. The `year` column records the observation year.
///
/// The source uses `NA` for missing values. The loader stores a missing numeric value as `NaN` and
/// a missing text value as an empty string. The `species` column has no missing values.
///
/// ## Citation
///
/// Horst, A. M., Hill, A. P., and Gorman, K. B. (2020).
/// "palmerpenguins: Palmer Archipelago (Antarctica) penguin data." R package version 0.1.0.
/// <https://allisonhorst.github.io/palmerpenguins/>
///
/// Gorman, K. B., Williams, T. D., and Fraser, W. R. (2014).
/// "Ecological sexual dimorphism and environmental variability within a community of
/// Antarctic penguins (genus *Pygoscelis*)." PLoS ONE 9(3), e90081.
///
/// # Examples
///
/// ```no_run
/// use dataset_ml::PalmerPenguins;
///
/// let download_dir = "./palmer_penguins";
///
/// let mut dataset = PalmerPenguins::new(download_dir);
/// let table = dataset.data().unwrap();
///
/// assert_eq!(table.n_samples(), 344);
/// assert_eq!(table.n_columns(), 8);
///
/// let measurements = table
///     .numeric_matrix(&[
///         "bill_length_mm",
///         "bill_depth_mm",
///         "flipper_length_mm",
///         "body_mass_g",
///     ])
///     .unwrap();
/// assert_eq!(measurements.shape(), &[344, 4]);
///
/// let species = table.column(PalmerPenguins::TARGET).unwrap().as_string().unwrap();
/// assert_eq!(species.len(), 344);
///
/// if let Some(table) = dataset.get_data_mut() {
///     if let Some(column) = table.column_mut("bill_length_mm") {
///         if let dataset_ml::ColumnData::Numeric(values) = column.data_mut() {
///             values[0] = 40.0;
///         }
///     }
/// }
/// assert!(dataset.get_data().is_some());
///
/// let owned = dataset.take_data().unwrap();
/// assert_eq!(owned.n_samples(), 344);
///
/// let owned = dataset.into_data().unwrap();
/// assert_eq!(owned.n_samples(), 344);
/// ```
#[derive(Debug)]
pub struct PalmerPenguins {
    /// Storage directory, load function, and cached table.
    dataset: Dataset<Table, DatasetError>,
}

impl PalmerPenguins {
    /// The columns the source designates as the model inputs, in source order.
    pub const FEATURE_NAMES: [&'static str; 6] = [
        "island",
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
        "sex",
    ];

    /// The column the source designates as the label.
    pub const TARGET: &'static str = "species";

    /// Create a new PalmerPenguins instance without loading data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory that stores the dataset.
    ///
    /// # Returns
    ///
    /// - `Self` - a `PalmerPenguins` instance ready for lazy loading.
    pub fn new(storage_dir: &str) -> Self {
        PalmerPenguins {
            dataset: Dataset::new(storage_dir, Self::load_data),
        }
    }

    /// Get and parse the Palmer Penguins dataset.
    fn load_data(dir: &str) -> Result<Table, DatasetError> {
        let file_path = acquire_dataset(
            dir,
            PENGUINS_FILENAME,
            PENGUINS_DATASET_NAME,
            Some(PENGUINS_SHA256),
            |temp_path| {
                download_to_with_retries(PENGUINS_DATA_URL, temp_path, None, DOWNLOAD_RETRIES)?;
                Ok(temp_path.join(PENGUINS_FILENAME))
            },
        )?;

        // The `csv` crate deserializes each row into the struct. The file has a
        // header row, so the loader skips it explicitly.
        let file = File::open(&file_path)?;
        let mut rdr = ReaderBuilder::new().has_headers(false).from_reader(file);

        let mut species = Vec::new();
        let mut island = Vec::new();
        let mut bill_length_mm = Vec::new();
        let mut bill_depth_mm = Vec::new();
        let mut flipper_length_mm = Vec::new();
        let mut body_mass_g = Vec::new();
        let mut sex = Vec::new();
        let mut year = Vec::new();

        for (idx, result) in rdr.deserialize::<PenguinRecord>().skip(1).enumerate() {
            let record =
                result.map_err(|e| DatasetError::csv_read_error(PENGUINS_DATASET_NAME, e))?;
            let line_num = idx + 2; // Count records from 1 and include the header.

            if !SPECIES.contains(&record.species.as_str()) {
                return Err(DatasetError::invalid_value(
                    PENGUINS_DATASET_NAME,
                    "species",
                    &record.species,
                    line_num,
                ));
            }
            species.push(record.species);

            // Missing (`NA`) values become empty strings.
            island.push(clean_categorical(record.island));

            // Missing (`NA`) values become `NaN`.
            bill_length_mm.push(parse_numeric(
                &record.bill_length_mm,
                "bill_length_mm",
                line_num,
            )?);
            bill_depth_mm.push(parse_numeric(
                &record.bill_depth_mm,
                "bill_depth_mm",
                line_num,
            )?);
            flipper_length_mm.push(parse_numeric(
                &record.flipper_length_mm,
                "flipper_length_mm",
                line_num,
            )?);
            body_mass_g.push(parse_numeric(&record.body_mass_g, "body_mass_g", line_num)?);
            sex.push(clean_categorical(record.sex));
            year.push(parse_numeric(&record.year, "year", line_num)?);
        }

        Table::new(
            PENGUINS_DATASET_NAME,
            vec![
                Column::new(Self::TARGET, ColumnData::String(Array1::from_vec(species))),
                Column::new(
                    Self::FEATURE_NAMES[0],
                    ColumnData::String(Array1::from_vec(island)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[1],
                    ColumnData::Numeric(Array1::from_vec(bill_length_mm)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[2],
                    ColumnData::Numeric(Array1::from_vec(bill_depth_mm)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[3],
                    ColumnData::Numeric(Array1::from_vec(flipper_length_mm)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[4],
                    ColumnData::Numeric(Array1::from_vec(body_mass_g)),
                ),
                Column::new(
                    Self::FEATURE_NAMES[5],
                    ColumnData::String(Array1::from_vec(sex)),
                ),
                Column::new("year", ColumnData::Numeric(Array1::from_vec(year))),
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

impl_ml_dataset!(PalmerPenguins, "palmer_penguins");
