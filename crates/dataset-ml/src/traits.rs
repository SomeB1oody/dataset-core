//! Shared operations for machine learning dataset loaders.
//!
//! Each built-in loader parses its source into a [`Table`].
//! The [`MlDataset`] trait gives these loaders a common interface for table access and cache control.
//!
//! - [`load`](MlDataset::load) loads the table if the cache is empty.
//! - [`peek`](MlDataset::peek) reads the cache without starting a load.
//! - [`unload`](MlDataset::unload) removes the table and returns it.
//! - [`invalidate`](MlDataset::invalidate) removes the table without returning it.
//! - [`n_samples`](MlDataset::n_samples) gets the sample count and loads the table if necessary.
//!
//! This module is always available. The `dataset` feature enables the built-in loaders.
//!
//! # Examples
//!
//! This example uses 2 built-in loaders and requires the `dataset` feature.
//!
//! ```no_run
//! # #[cfg(feature = "dataset")]
//! # {
//! use dataset_ml::traits::MlDataset;
//! use dataset_ml::{Iris, SmsSpam};
//!
//! fn describe<D: MlDataset>(dataset: &D) -> String {
//!     format!("{} ({} samples)", D::NAME, dataset.n_samples().unwrap())
//! }
//!
//! assert_eq!(describe(&Iris::new("./data")), "iris (150 samples)");
//! assert_eq!(describe(&SmsSpam::new("./data")), "sms_spam (5574 samples)");
//! # }
//! ```

use crate::table::Table;
use dataset_core::{Dataset, DatasetError};

/// Common operations for loaders with a cached table.
///
/// Implement the 3 container access methods to use the default cache and table operations.
///
/// # Examples
///
/// ```rust
/// use dataset_core::{Dataset, DatasetError};
/// use dataset_ml::table::Table;
/// use dataset_ml::traits::MlDataset;
///
/// struct MyDataset {
///     dataset: Dataset<Table, DatasetError>,
/// }
///
/// impl MlDataset for MyDataset {
///     const NAME: &'static str = "my_dataset";
///
///     fn dataset(&self) -> &Dataset<Table, DatasetError> {
///         &self.dataset
///     }
///
///     fn dataset_mut(&mut self) -> &mut Dataset<Table, DatasetError> {
///         &mut self.dataset
///     }
///
///     fn into_dataset(self) -> Dataset<Table, DatasetError> {
///         self.dataset
///     }
/// }
/// ```
pub trait MlDataset: Sized {
    /// The dataset identifier that appears in error messages.
    const NAME: &'static str;

    /// Borrow the underlying container.
    ///
    /// # Returns
    ///
    /// - `&Dataset<Table, DatasetError>` - A shared reference to the container.
    fn dataset(&self) -> &Dataset<Table, DatasetError>;

    /// Borrow the underlying container mutably.
    ///
    /// # Returns
    ///
    /// - `&mut Dataset<Table, DatasetError>` - A mutable reference to the container.
    fn dataset_mut(&mut self) -> &mut Dataset<Table, DatasetError>;

    /// Consume the loader and return the underlying container.
    ///
    /// # Returns
    ///
    /// - `Dataset<Table, DatasetError>` - The container that the loader held.
    fn into_dataset(self) -> Dataset<Table, DatasetError>;

    /// Load the dataset if needed and borrow the table.
    ///
    /// # Returns
    ///
    /// - `&Table` - A shared reference to the cached table.
    ///
    /// # Panics
    ///
    /// This method propagates a panic from the loader.
    ///
    /// # Errors
    ///
    /// - `DatasetError` - The error from the loader. The cache stays empty on error.
    ///
    /// # Performance
    ///
    /// After a successful load, this method reads the cache without taking the mutex.
    fn load(&self) -> Result<&Table, DatasetError> {
        self.dataset().load()
    }

    /// Load the dataset if needed and borrow the table mutably.
    ///
    /// # Returns
    ///
    /// - `&mut Table` - A mutable reference to the cached table.
    ///
    /// # Notes
    ///
    /// Changes through this reference stay in the cache.
    ///
    /// # Panics
    ///
    /// This method propagates a panic from the loader.
    ///
    /// # Errors
    ///
    /// - `DatasetError` - The error from the loader. The cache stays empty on error.
    fn load_mut(&mut self) -> Result<&mut Table, DatasetError> {
        self.dataset_mut().load_mut()
    }

    /// Borrow the table without starting a load.
    ///
    /// # Returns
    ///
    /// - `Option<&Table>` - A reference to the cached table if the cache contains it.
    fn peek(&self) -> Option<&Table> {
        self.dataset().get()
    }

    /// Remove the cached table without starting a load.
    ///
    /// # Returns
    ///
    /// - `Option<Table>` - The removed table if the cache contained it.
    fn unload(&mut self) -> Option<Table> {
        self.dataset_mut().take()
    }

    /// Check whether the cache holds the table without starting a load.
    ///
    /// # Returns
    ///
    /// - `bool` - `true` if the cache contains the table, or `false` if it does not.
    fn is_loaded(&self) -> bool {
        self.dataset().is_loaded()
    }

    /// Get the storage directory path.
    ///
    /// # Returns
    ///
    /// - `&str` - The directory path that the container passes to its loader.
    fn storage_dir(&self) -> &str {
        self.dataset().storage_dir()
    }

    /// Drop the cached table, keeping the loader usable.
    ///
    /// The next call to [`load`](Self::load) or [`load_mut`](Self::load_mut) runs the loader again.
    fn invalidate(&mut self) {
        self.dataset_mut().invalidate();
    }

    /// Get the number of samples, loading the table if needed.
    ///
    /// # Returns
    ///
    /// - `usize` - The sample count recorded when the table was created.
    ///
    /// # Panics
    ///
    /// This method propagates a panic from the loader.
    ///
    /// # Errors
    ///
    /// - `DatasetError` - The error from the loader.
    fn n_samples(&self) -> Result<usize, DatasetError> {
        Ok(self.load()?.n_samples())
    }
}

/// Implement the 3 [`MlDataset`] container access methods for a loader with a `dataset` field.
#[cfg(feature = "dataset")]
macro_rules! impl_ml_dataset {
    ($struct_name:ident, $name:literal) => {
        impl $crate::traits::MlDataset for $struct_name {
            const NAME: &'static str = $name;

            fn dataset(
                &self,
            ) -> &::dataset_core::Dataset<$crate::table::Table, ::dataset_core::DatasetError> {
                &self.dataset
            }

            fn dataset_mut(
                &mut self,
            ) -> &mut ::dataset_core::Dataset<$crate::table::Table, ::dataset_core::DatasetError>
            {
                &mut self.dataset
            }

            fn into_dataset(
                self,
            ) -> ::dataset_core::Dataset<$crate::table::Table, ::dataset_core::DatasetError> {
                self.dataset
            }
        }
    };
}

#[cfg(feature = "dataset")]
pub(crate) use impl_ml_dataset;
