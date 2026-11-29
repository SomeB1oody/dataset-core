//! A generic, thread-safe dataset container with lazy loading and caching.
//!
//! A [`Dataset`] stores a directory path and a loader. The loader receives the directory path.
//! It can read local files, download remote files, query a database, or generate data in memory.
//! The container caches the first successful result until you clear the cache.
//! Reads of cached data return references to the stored value.
//!
//! # Feature Flags
//!
//! The `utils` feature adds functions to download files, extract archives, and check SHA-256 hashes.
//! It also adds a file cache helper, a Latin-1 reader, and error types for file operations and parsing.
//! With the feature disabled, the crate uses only the standard library.
//!
//! # Examples
//!
//! ```rust
//! use dataset_core::Dataset;
//!
//! fn my_loader(_dir: &str) -> Result<Vec<String>, std::io::Error> {
//!     Ok(vec!["hello".to_string(), "world".to_string()])
//! }
//!
//! // The caller supplies the loader once, at construction time.
//! let mut ds: Dataset<Vec<String>, std::io::Error> = Dataset::new("./my_data", my_loader);
//!
//! // The first call runs the loader. Later calls return the cached reference.
//! let data = ds.load().unwrap();
//! assert_eq!(data.len(), 2);
//!
//! let data_again = ds.load().unwrap();
//! assert!(std::ptr::eq(data, data_again));
//!
//! // `get` borrows the cached value. It does not run the loader.
//! // `get_mut` edits the cached value in place.
//! assert!(ds.get().is_some());
//! if let Some(v) = ds.get_mut() {
//!     v[0] = "HELLO".to_string();
//! }
//! assert_eq!(ds.get().unwrap()[0], "HELLO");
//!
//! // Move the cached value out without cloning. `take` leaves `ds` reusable.
//! // A later `load` call re-runs the loader. `into_inner` consumes `ds`.
//! let owned = ds.take().unwrap();
//! assert_eq!(owned.len(), 2);
//! assert!(!ds.is_loaded());
//!
//! ds.load().unwrap();
//! let owned = ds.into_inner().unwrap();
//! assert_eq!(owned.len(), 2);
//! ```
//!
//! Use `set_loader` to replace the loader and clear the cache.
//!
//! ```rust
//! use dataset_core::Dataset;
//!
//! let mut ds: Dataset<i32, std::convert::Infallible> = Dataset::new("./data", |_| Ok(1));
//! assert_eq!(*ds.load().unwrap(), 1);
//!
//! ds.set_loader(|_| Ok(2));
//! assert!(!ds.is_loaded());
//! assert_eq!(*ds.load().unwrap(), 2);
//! ```

#[cfg(feature = "utils")]
pub use error::{DataFormatErrorKind, DatasetError};
use std::sync::{Mutex, OnceLock};
#[cfg(feature = "utils")]
pub use utils::{
    acquire_dataset, download_to, download_to_with_retries, gunzip, read_latin1, sha256_file,
    untar, untar_gz, unzip, verify_sha256,
};

/// A boxed loader that multiple threads can share.
type Loader<T, E> = Box<dyn Fn(&str) -> Result<T, E> + Send + Sync>;

/// A generic, thread-safe dataset container with lazy loading and in-memory caching.
///
/// The container stores a directory path and a loader. [`Dataset::load`] passes this path
/// to the loader when the cache is empty. The loader chooses how to get and parse the data.
///
/// # Type Parameters
///
/// - `T` - The type of the parsed dataset. It can be an array, a custom struct, or another type.
/// - `E` - The error type that the loader returns.
///
/// # Thread Safety
///
/// `Dataset<T, E>` implements `Send` when `T` implements `Send`.
/// It implements `Sync` when `T` implements `Send + Sync`.
/// An internal mutex permits only 1 thread to run the loader at a time.
/// After a successful load, all threads share the cached result.
///
/// # Examples
///
/// ```rust
/// use dataset_core::Dataset;
///
/// fn my_loader(_dir: &str) -> Result<Vec<String>, std::io::Error> {
///     Ok(vec!["hello".to_string(), "world".to_string()])
/// }
///
/// // The caller supplies the loader once, at construction time.
/// let mut dataset: Dataset<Vec<String>, std::io::Error> = Dataset::new("./my_data", my_loader);
///
/// // The first call to `load` triggers the loader.
/// let data = dataset.load().unwrap();
/// assert_eq!(data.len(), 2);
///
/// // Later calls return the cached reference.
/// let data_again = dataset.load().unwrap();
/// assert!(std::ptr::eq(data, data_again));
///
/// // Check whether the data is loaded.
/// assert!(dataset.is_loaded());
///
/// // `get_mut` edits the cached value in place.
/// if let Some(v) = dataset.get_mut() {
///     v[0] = "HELLO".to_string();
/// }
/// assert_eq!(dataset.get().unwrap()[0], "HELLO");
///
/// // Move the cached value out without cloning.
/// // `take` leaves `dataset` reusable. `into_inner` consumes it.
/// let owned = dataset.take().unwrap();
/// assert_eq!(owned.len(), 2);
/// assert!(!dataset.is_loaded());
///
/// dataset.load().unwrap();
/// let owned = dataset.into_inner().unwrap();
/// assert_eq!(owned.len(), 2);
/// ```
pub struct Dataset<T, E> {
    /// Directory path that the loader receives.
    storage_dir: String,
    /// Function that gets the dataset.
    loader: Loader<T, E>,
    /// Cached value from the most recent successful load.
    data: OnceLock<T>,
    /// Lock that permits only 1 thread to run the loader at a time.
    init_lock: Mutex<()>,
}

impl<T, E> Dataset<T, E> {
    /// Create a new `Dataset` without loading any data.
    ///
    /// # Parameters
    ///
    /// - `storage_dir` - The directory path to pass to the loader.
    /// - `loader` - The closure or function that takes the directory path and returns `Result<T, E>`.
    ///
    /// # Returns
    ///
    /// - `Self` - A dataset with an empty cache.
    ///
    /// # Notes
    ///
    /// This method stores the directory path and the loader. It does no file or network I/O.
    pub fn new(
        storage_dir: &str,
        loader: impl Fn(&str) -> Result<T, E> + Send + Sync + 'static,
    ) -> Self {
        Dataset {
            storage_dir: storage_dir.to_string(),
            loader: Box::new(loader),
            data: OnceLock::new(),
            init_lock: Mutex::new(()),
        }
    }

    /// Load the dataset and cache the value.
    ///
    /// # Returns
    ///
    /// - `&T` - A reference to the cached value.
    ///
    /// # Notes
    ///
    /// If the cache is empty, the method calls the loader with the storage directory path.
    /// When several threads call this method, only 1 thread runs the loader at a time.
    /// If the loader returns an error, a subsequent call tries again.
    ///
    /// # Panics
    ///
    /// This method propagates a panic from the loader. A later call can still use the dataset.
    ///
    /// # Errors
    ///
    /// - `E` - The error from the loader. The cache stays empty when the loader returns an error.
    ///
    /// # Performance
    ///
    /// Once the cache contains a value, this method returns a reference without taking the mutex.
    pub fn load(&self) -> Result<&T, E> {
        if let Some(data) = self.data.get() {
            return Ok(data);
        }

        // Recover from a poisoned lock after a loader panic. The lock has no data to repair.
        let _guard = self.init_lock.lock().unwrap_or_else(|e| e.into_inner());

        // Another thread may have filled the cache while this thread waited for the lock.
        if let Some(data) = self.data.get() {
            return Ok(data);
        }

        let value = (self.loader)(&self.storage_dir)?;
        let _ = self.data.set(value);

        Ok(self
            .data
            .get()
            .expect("data should be set after successful load"))
    }

    /// Load the dataset and get a mutable reference to the cached value.
    ///
    /// # Returns
    ///
    /// - `&mut T` - A mutable reference to the cached value.
    ///
    /// # Notes
    ///
    /// If the cache is empty, the method runs the loader.
    /// Changes through the returned reference stay in the cache.
    ///
    /// # Panics
    ///
    /// This method propagates a panic from the loader.
    ///
    /// # Errors
    ///
    /// - `E` - The error from the loader. The cache stays empty when the loader returns an error.
    pub fn load_mut(&mut self) -> Result<&mut T, E> {
        // Load the value before taking a mutable reference.
        self.load()?;

        Ok(self
            .data
            .get_mut()
            .expect("data should be set after successful load"))
    }

    /// Replace the loader and clear the cache.
    ///
    /// # Parameters
    ///
    /// - `loader` - The replacement loader that takes the directory path and returns `Result<T, E>`.
    ///
    /// # Notes
    ///
    /// The next call to [`Dataset::load`] or [`Dataset::load_mut`] uses the replacement loader.
    pub fn set_loader(&mut self, loader: impl Fn(&str) -> Result<T, E> + Send + Sync + 'static) {
        self.loader = Box::new(loader);
        self.invalidate();
    }

    /// Drop the cached value. This keeps the current loader.
    ///
    /// The next call to [`Dataset::load`] or [`Dataset::load_mut`] runs the current loader.
    pub fn invalidate(&mut self) {
        let _ = self.data.take();
    }

    /// Check whether the dataset is loaded into memory.
    ///
    /// # Returns
    ///
    /// - `bool` - `true` if the cache contains a value, or `false` if the cache is empty.
    pub fn is_loaded(&self) -> bool {
        self.data.get().is_some()
    }

    /// Get the storage directory path.
    ///
    /// # Returns
    ///
    /// - `&str` - The storage directory path that the loader receives.
    pub fn storage_dir(&self) -> &str {
        &self.storage_dir
    }

    /// Get a reference to the cached value.
    ///
    /// # Returns
    ///
    /// - `Option<&T>` - A reference to the cached value, or `None` if the cache is empty.
    ///
    /// # Notes
    ///
    /// This method does not run the loader.
    pub fn get(&self) -> Option<&T> {
        self.data.get()
    }

    /// Get a mutable reference to the cached value.
    ///
    /// # Returns
    ///
    /// - `Option<&mut T>` - A mutable reference to the cached value, or `None` if the cache is empty.
    ///
    /// # Notes
    ///
    /// This method does not run the loader. Changes through the returned reference stay in the cache.
    pub fn get_mut(&mut self) -> Option<&mut T> {
        self.data.get_mut()
    }

    /// Consume the dataset and move out the cached value.
    ///
    /// # Returns
    ///
    /// - `Option<T>` - The cached value, or `None` if the cache is empty.
    ///
    /// # Notes
    ///
    /// This method does not run the loader or clone the value.
    #[must_use = "this consumes the Dataset; discarding the returned value drops the loaded data"]
    pub fn into_inner(self) -> Option<T> {
        self.data.into_inner()
    }

    /// Move the cached value out of the dataset and clear the cache.
    ///
    /// # Returns
    ///
    /// - `Option<T>` - The cached value, or `None` if the cache is empty.
    ///
    /// # Notes
    ///
    /// This method does not run the loader or clone the value.
    /// The next call to [`Dataset::load`] or [`Dataset::load_mut`] runs the loader.
    #[must_use = "discarding the returned value drops the data taken out of the Dataset"]
    pub fn take(&mut self) -> Option<T> {
        self.data.take()
    }
}

impl<T, E> std::fmt::Debug for Dataset<T, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dataset")
            .field("storage_dir", &self.storage_dir)
            .field("data_loaded", &self.is_loaded())
            .finish()
    }
}

/// Error types for dataset loading and parsing.
#[cfg(feature = "utils")]
pub mod error;

/// Functions to download, extract, verify, and cache dataset files.
#[cfg(feature = "utils")]
pub mod utils;
