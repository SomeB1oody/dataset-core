//! Errors for dataset loading and parsing.
//!
//! [`DatasetError`] covers downloads, file operations, validation, and data format checks.
//! [`DataFormatErrorKind`] records details such as line numbers, field names, and expected values.
//! Use the constructors on [`DatasetError`] to report common failures with consistent messages.

use ureq::Error as UreqError;
use zip::result::ZipError;

/// Data format errors that can occur during dataset parsing.
#[derive(Debug, thiserror::Error)]
pub enum DataFormatErrorKind {
    /// The parser cannot read a CSV record.
    #[error("[{dataset_name}] failed to read CSV record: {error}")]
    CsvReadError {
        /// Dataset identifier.
        dataset_name: String,
        /// The underlying CSV error message.
        error: String,
    },
    /// The row has an unexpected number of columns.
    #[error(
        "[{dataset_name}] invalid column count at line {line_num}: expected {expected}, got {actual}"
    )]
    InvalidColumnCount {
        /// Dataset identifier.
        dataset_name: String,
        /// Expected number of columns.
        expected: usize,
        /// Actual number of columns found.
        actual: usize,
        /// Line number (1-based).
        line_num: usize,
    },
    /// The parser cannot convert a field value to the target type.
    #[error("[{dataset_name}] failed to parse `{field_name}` at line {line_num}: {error}")]
    ParseFailed {
        /// Dataset identifier.
        dataset_name: String,
        /// Field name that failed to parse.
        field_name: String,
        /// Line number (1-based).
        line_num: usize,
        /// The underlying parse error message.
        error: String,
    },
    /// A field value fails validation.
    #[error("[{dataset_name}] invalid value for `{field_name}` at line {line_num}: `{value}`")]
    InvalidValue {
        /// Dataset identifier.
        dataset_name: String,
        /// Field name with invalid value.
        field_name: String,
        /// The invalid value.
        value: String,
        /// Line number (1-based), or `0` if no source line applies.
        line_num: usize,
    },
    /// The total parsed data length does not match expected dimensions.
    #[error("[{dataset_name}] invalid `{field_name}` length: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Dataset identifier.
        dataset_name: String,
        /// Field name that failed the length check.
        field_name: String,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// The dataset is empty.
    #[error("[{dataset_name}] is empty")]
    EmptyDataset {
        /// Dataset identifier.
        dataset_name: String,
    },
    /// The shape and data cannot form an array.
    #[error("[{dataset_name}] failed to build `{array_name}` array: {error}")]
    ArrayShapeError {
        /// Dataset identifier.
        dataset_name: String,
        /// Array name that failed to build.
        array_name: String,
        /// The underlying shape error message.
        error: String,
    },
    /// The requested column is not in the dataset.
    #[error("[{dataset_name}] no column named `{column_name}`")]
    UnknownColumn {
        /// Dataset identifier.
        dataset_name: String,
        /// The requested column name.
        column_name: String,
    },
    /// The column holds values of a type the operation cannot use.
    #[error(
        "[{dataset_name}] column `{column_name}` holds `{actual}` values, expected `{expected}`"
    )]
    ColumnTypeMismatch {
        /// Dataset identifier.
        dataset_name: String,
        /// The column with the unusable type.
        column_name: String,
        /// The type the operation needs.
        expected: String,
        /// The type the column holds.
        actual: String,
    },
}

/// Error type used by dataset loading utilities.
#[derive(Debug, thiserror::Error)]
pub enum DatasetError {
    /// A download request fails.
    #[error("Download error: {0}")]
    DownloadError(#[from] UreqError),

    /// An input, option, or checksum fails validation.
    #[error("Validation error: {0}")]
    ValidationError(String),

    /// The utility cannot open or extract a ZIP archive.
    #[error("Unzip error: {0}")]
    UnzipError(#[from] ZipError),

    /// An input or output operation fails.
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),

    /// The data does not have the expected format.
    #[error("Data format error: {0}")]
    DataFormatError(#[from] DataFormatErrorKind),
}

impl DatasetError {
    /// Create a SHA-256 validation error for a file.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier used in the error prefix.
    /// - `file_name` - The name of the file with an unexpected SHA-256 hash.
    ///
    /// # Returns
    ///
    /// - `Self` - A validation error that names the dataset file.
    pub fn sha256_validation_failed(dataset_name: &str, file_name: &str) -> Self {
        Self::ValidationError(format!(
            "[{}] SHA256 validation failed for file `{}`",
            dataset_name, file_name
        ))
    }

    /// Create a CSV read error.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    /// - `error` - The underlying CSV error.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error with the CSV reader message.
    pub fn csv_read_error(dataset_name: &str, error: impl std::fmt::Display) -> Self {
        Self::DataFormatError(DataFormatErrorKind::CsvReadError {
            dataset_name: dataset_name.to_string(),
            error: error.to_string(),
        })
    }

    /// Create a data format error for an unexpected column count.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier used in the error prefix.
    /// - `expected` - The expected number of columns.
    /// - `actual` - The actual number of columns found.
    /// - `line_num` - The line number (1-based) where the error occurred.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error with the expected and actual column counts.
    pub fn invalid_column_count(
        dataset_name: &str,
        expected: usize,
        actual: usize,
        line_num: usize,
    ) -> Self {
        Self::DataFormatError(DataFormatErrorKind::InvalidColumnCount {
            dataset_name: dataset_name.to_string(),
            expected,
            actual,
            line_num,
        })
    }

    /// Create a data format error when a field cannot be parsed.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    /// - `field_name` - The name of the field that the parser cannot read.
    /// - `line_num` - The line number (1-based) where the error occurred.
    /// - `err` - The underlying parser error detail.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error with the parser message.
    pub fn parse_failed(
        dataset_name: &str,
        field_name: &str,
        line_num: usize,
        err: impl std::fmt::Display,
    ) -> Self {
        Self::DataFormatError(DataFormatErrorKind::ParseFailed {
            dataset_name: dataset_name.to_string(),
            field_name: field_name.to_string(),
            line_num,
            error: err.to_string(),
        })
    }

    /// Create a data format error for an invalid field value.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    /// - `field_name` - The name of the field with an invalid value.
    /// - `value` - The invalid raw value.
    /// - `line_num` - The line number (1-based), or `0` if no source line applies.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error with the invalid value.
    pub fn invalid_value(
        dataset_name: &str,
        field_name: &str,
        value: &str,
        line_num: usize,
    ) -> Self {
        Self::DataFormatError(DataFormatErrorKind::InvalidValue {
            dataset_name: dataset_name.to_string(),
            field_name: field_name.to_string(),
            value: value.to_string(),
            line_num,
        })
    }

    /// Create a data format error for a vector or row with an unexpected length.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    /// - `field_name` - The name of the field to check.
    /// - `expected` - The expected length.
    /// - `actual` - The actual length.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error with the expected and actual lengths.
    pub fn length_mismatch(
        dataset_name: &str,
        field_name: &str,
        expected: usize,
        actual: usize,
    ) -> Self {
        Self::DataFormatError(DataFormatErrorKind::LengthMismatch {
            dataset_name: dataset_name.to_string(),
            field_name: field_name.to_string(),
            expected,
            actual,
        })
    }

    /// Create a data format error for an array with an invalid shape.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    /// - `array_name` - The name of the array that the parser cannot build.
    /// - `err` - The underlying ndarray shape construction error detail.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error with the array shape error message.
    pub fn array_shape_error(
        dataset_name: &str,
        array_name: &str,
        err: impl std::fmt::Display,
    ) -> Self {
        Self::DataFormatError(DataFormatErrorKind::ArrayShapeError {
            dataset_name: dataset_name.to_string(),
            array_name: array_name.to_string(),
            error: err.to_string(),
        })
    }

    /// Create an empty dataset error.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error for a dataset with no entries.
    pub fn empty_dataset(dataset_name: &str) -> Self {
        Self::DataFormatError(DataFormatErrorKind::EmptyDataset {
            dataset_name: dataset_name.to_string(),
        })
    }

    /// Create an unknown column error.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    /// - `column_name` - The requested column name.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error that names the missing column.
    pub fn unknown_column(dataset_name: &str, column_name: &str) -> Self {
        Self::DataFormatError(DataFormatErrorKind::UnknownColumn {
            dataset_name: dataset_name.to_string(),
            column_name: column_name.to_string(),
        })
    }

    /// Create a column type mismatch error.
    ///
    /// # Parameters
    ///
    /// - `dataset_name` - The dataset identifier.
    /// - `column_name` - The column with the unusable type.
    /// - `expected` - The type the operation needs.
    /// - `actual` - The type the column holds.
    ///
    /// # Returns
    ///
    /// - `Self` - A data format error with the expected and actual column types.
    pub fn column_type_mismatch(
        dataset_name: &str,
        column_name: &str,
        expected: &str,
        actual: &str,
    ) -> Self {
        Self::DataFormatError(DataFormatErrorKind::ColumnTypeMismatch {
            dataset_name: dataset_name.to_string(),
            column_name: column_name.to_string(),
            expected: expected.to_string(),
            actual: actual.to_string(),
        })
    }
}
