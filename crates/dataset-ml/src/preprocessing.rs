//! Dataset splitting, feature scaling, and categorical encoding.
//!
//! The split functions return row indices. Apply the same indices to features and labels.
//! Use [`ndarray`]'s `select` method with `Axis(0)` to select rows.
//!
//! The split functions use a SplitMix64 generator with an explicit `u64` seed.
//! The same inputs and seed produce the same results.
//!
//! The scalers compute column statistics from finite values and preserve non-finite values.
//! Fit on training rows, then apply the same statistics to test rows.
//!
//! # Examples
//!
//! This example requires the `dataset` feature.
//!
//! ```no_run
//! # #[cfg(feature = "dataset")]
//! # {
//! use dataset_ml::Iris;
//! use dataset_ml::preprocessing::train_test_split;
//! use ndarray::Axis;
//!
//! let dataset = Iris::new("./data");
//! let table = dataset.data().unwrap();
//!
//! let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();
//! let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();
//!
//! let (train, test) = train_test_split(features.nrows(), 0.2, 42).unwrap();
//!
//! let train_x = features.select(Axis(0), &train);
//! let train_y = species.select(Axis(0), &train);
//! let test_x = features.select(Axis(0), &test);
//! let test_y = species.select(Axis(0), &test);
//!
//! assert_eq!(train_x.nrows(), 120);
//! assert_eq!(test_x.nrows(), 30);
//! # }
//! ```

use dataset_core::DatasetError;
use ndarray::{Array1, Array2, ArrayView2};
use std::collections::HashMap;

/// The name this module uses to tag its errors.
const MODULE_NAME: &str = "preprocessing";

/// The train and held-out row indices from a split.
///
/// The 2 lists have no common indices.
/// The held-out rows are for testing or validation.
pub type IndexSplit = (Vec<usize>, Vec<usize>);

/// A deterministic SplitMix64 generator.
struct SplitMix64 {
    /// The current generator state.
    state: u64,
}

impl SplitMix64 {
    /// The increment for each generator step.
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

    /// Seed a generator. Every `u64` is a valid seed, including `0`.
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Produce the next 64-bit output and advance the state.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(Self::GAMMA);

        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        z ^ (z >> 31)
    }

    /// Produce a uniformly distributed value in `0..bound`.
    ///
    /// Discard some draws before taking the remainder to avoid bias.
    ///
    /// # Panics
    ///
    /// Panics if `bound` is 0.
    fn below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "bound must be positive");

        // Accept a range whose size is a multiple of `bound`.
        let limit = u64::MAX - (u64::MAX % bound) - (bound - 1);

        loop {
            let value = self.next_u64();
            if value <= limit {
                return value % bound;
            }
        }
    }

    /// Shuffle a slice in place with an unbiased Fisher-Yates pass.
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            items.swap(i, j);
        }
    }
}

/// Return `0..n_samples` in a deterministic pseudo-random order.
///
/// Use these indices to reorder a dataset without splitting it.
///
/// # Parameters
///
/// - `n_samples` - How many indices to produce.
/// - `seed` - Seed for the internal generator. The same seed always yields the same order.
///
/// # Returns
///
/// - `Vec<usize>` - A permutation of `0..n_samples`.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::shuffled_indices;
///
/// let order = shuffled_indices(5, 42);
/// assert_eq!(order.len(), 5);
///
/// // Each index occurs 1 time.
/// let mut sorted = order.clone();
/// sorted.sort_unstable();
/// assert_eq!(sorted, vec![0, 1, 2, 3, 4]);
///
/// // The same seed gives the same order.
/// assert_eq!(shuffled_indices(5, 42), order);
/// ```
pub fn shuffled_indices(n_samples: usize, seed: u64) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..n_samples).collect();
    SplitMix64::new(seed).shuffle(&mut indices);

    indices
}

/// Split `0..n_samples` into shuffled train and test index lists.
///
/// The function rounds `n_samples * test_ratio` to get the requested test size.
/// For 1 sample, the test set is empty. For 2 or more, each set gets at least 1 sample.
/// Use [`stratified_split`] to distribute samples of each class between the sets.
///
/// # Parameters
///
/// - `n_samples` - Total number of samples to split.
/// - `test_ratio` - Fraction of samples to place in the test set, in `0.0..=1.0`.
/// - `seed` - Seed for the internal generator. The same seed always yields the same split.
///
/// # Returns
///
/// - `IndexSplit` - The `(train, test)` row indices. Together they are
///   a permutation of `0..n_samples`, and they never overlap.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::train_test_split;
///
/// let (train, test) = train_test_split(150, 0.2, 42).unwrap();
/// assert_eq!(train.len(), 120);
/// assert_eq!(test.len(), 30);
///
/// // Each sample appears in 1 set.
/// let mut all: Vec<usize> = train.iter().chain(test.iter()).copied().collect();
/// all.sort_unstable();
/// assert_eq!(all, (0..150).collect::<Vec<_>>());
/// ```
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `EmptyDataset` - If `n_samples` is 0.
/// - `DatasetError::ValidationError` - If `test_ratio` is outside `0.0..=1.0` or is non-finite.
pub fn train_test_split(
    n_samples: usize,
    test_ratio: f64,
    seed: u64,
) -> Result<IndexSplit, DatasetError> {
    if n_samples == 0 {
        return Err(DatasetError::empty_dataset(MODULE_NAME));
    }
    validate_ratio(test_ratio)?;

    let n_test = test_size(n_samples, test_ratio);

    let mut indices = shuffled_indices(n_samples, seed);
    let test = indices.split_off(n_samples - n_test);

    Ok((indices, test))
}

/// Split into train and test index lists that preserve each class's proportion.
///
/// Split each class independently to keep class proportions similar in both sets.
/// Each class with at least 2 samples contributes at least 1 sample to each set.
/// A class with 1 sample contributes that sample to the train set.
///
/// # Parameters
///
/// - `labels` - The class label of each sample. Labels must support hashing and equality.
/// - `test_ratio` - Fraction of each class to place in the test set, in `0.0..=1.0`.
/// - `seed` - Seed for the internal generator. The same seed always yields the same split.
///
/// # Returns
///
/// - `IndexSplit` - The `(train, test)` row indices, each in shuffled
///   order. Together they are a permutation of `0..labels.len()`.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::stratified_split;
///
/// // 9 samples have label "a". 1 sample has label "b".
/// let labels = ["a", "a", "a", "a", "a", "a", "a", "a", "a", "b"];
/// let (train, test) = stratified_split(&labels, 0.5, 7).unwrap();
///
/// // The only sample of class "b" stays in the train set.
/// assert!(train.contains(&9));
/// assert_eq!(train.len() + test.len(), 10);
/// ```
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `EmptyDataset` - If `labels` is empty.
/// - `DatasetError::ValidationError` - If `test_ratio` is outside `0.0..=1.0` or is non-finite.
pub fn stratified_split<T: std::hash::Hash + Eq>(
    labels: &[T],
    test_ratio: f64,
    seed: u64,
) -> Result<IndexSplit, DatasetError> {
    if labels.is_empty() {
        return Err(DatasetError::empty_dataset(MODULE_NAME));
    }
    validate_ratio(test_ratio)?;

    // Record classes in order of appearance for reproducible splits.
    let mut order: Vec<&T> = Vec::new();
    let mut groups: HashMap<&T, Vec<usize>> = HashMap::new();
    for (index, label) in labels.iter().enumerate() {
        groups.entry(label).or_insert_with(|| {
            order.push(label);
            Vec::new()
        });
        groups.get_mut(label).expect("group exists").push(index);
    }

    let mut rng = SplitMix64::new(seed);
    let mut train = Vec::with_capacity(labels.len());
    let mut test = Vec::new();

    for label in order {
        let mut group = groups.remove(label).expect("group exists");
        rng.shuffle(&mut group);

        // Keep a class of 1 sample in the train set.
        let n_test = if group.len() < 2 {
            0
        } else {
            test_size(group.len(), test_ratio)
        };

        let group_test = group.split_off(group.len() - n_test);
        train.extend(group);
        test.extend(group_test);
    }

    // Shuffle both sets to mix the classes.
    rng.shuffle(&mut train);
    rng.shuffle(&mut test);

    Ok((train, test))
}

/// Partition `0..n_samples` into `k` cross-validation folds.
///
/// This function shuffles the samples and divides them into `k` folds.
/// The fold sizes differ by at most 1 sample.
/// Each result uses 1 fold for validation and the other folds for training.
///
/// # Parameters
///
/// - `n_samples` - Total number of samples to partition.
/// - `k` - Number of folds. Must be at least 2 and at most `n_samples`.
/// - `seed` - Seed for the internal generator. The same seed always yields the same folds.
///
/// # Returns
///
/// - `Vec<IndexSplit>` - `k` pairs of `(train, validation)` row indices.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::k_fold_indices;
///
/// let folds = k_fold_indices(10, 5, 42).unwrap();
/// assert_eq!(folds.len(), 5);
///
/// for (train, validation) in &folds {
///     assert_eq!(validation.len(), 2);
///     assert_eq!(train.len(), 8);
/// }
///
/// // Each sample appears in 1 validation set.
/// let mut validated: Vec<usize> = folds.iter().flat_map(|(_, v)| v.clone()).collect();
/// validated.sort_unstable();
/// assert_eq!(validated, (0..10).collect::<Vec<_>>());
/// ```
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `EmptyDataset` - If `n_samples` is 0.
/// - `DatasetError::ValidationError` - If `k` is less than 2 or greater than `n_samples`.
///
/// # Performance
///
/// The result stores `k * n_samples` indices.
pub fn k_fold_indices(
    n_samples: usize,
    k: usize,
    seed: u64,
) -> Result<Vec<IndexSplit>, DatasetError> {
    if n_samples == 0 {
        return Err(DatasetError::empty_dataset(MODULE_NAME));
    }
    if k < 2 || k > n_samples {
        return Err(DatasetError::ValidationError(format!(
            "[{MODULE_NAME}] k must be between 2 and n_samples ({n_samples}), got {k}"
        )));
    }

    let indices = shuffled_indices(n_samples, seed);

    // Give the first `n_samples % k` folds 1 extra sample each.
    let base = n_samples / k;
    let remainder = n_samples % k;

    let mut folds = Vec::with_capacity(k);
    let mut start = 0;
    for fold in 0..k {
        let len = base + usize::from(fold < remainder);
        let end = start + len;

        let validation = indices[start..end].to_vec();
        let train = indices[..start]
            .iter()
            .chain(indices[end..].iter())
            .copied()
            .collect();

        folds.push((train, validation));
        start = end;
    }

    Ok(folds)
}

/// Map labels to consecutive integer codes in sorted class order.
///
/// # Parameters
///
/// - `labels` - The per-sample labels to encode.
///
/// # Returns
///
/// - `(Array1<usize>, Vec<T>)` - The per-sample codes, and the sorted class list
///   where index `i` is the class encoded as `i`.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::label_encode;
/// use ndarray::array;
///
/// let labels = array!["virginica", "setosa", "setosa", "versicolor"];
/// let (codes, classes) = label_encode(&labels).unwrap();
///
/// // Codes follow alphabetical order.
/// assert_eq!(classes, vec!["setosa", "versicolor", "virginica"]);
/// assert_eq!(codes, array![2, 0, 0, 1]);
///
/// // Decode a prediction through the class list.
/// assert_eq!(classes[codes[0]], "virginica");
/// ```
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `EmptyDataset` - If `labels` is empty.
pub fn label_encode<T: Clone + Ord>(
    labels: &Array1<T>,
) -> Result<(Array1<usize>, Vec<T>), DatasetError> {
    if labels.is_empty() {
        return Err(DatasetError::empty_dataset(MODULE_NAME));
    }

    let mut classes: Vec<T> = labels.iter().cloned().collect();
    classes.sort_unstable();
    classes.dedup();

    let codes = labels.mapv(|label| {
        classes
            .binary_search(&label)
            .expect("every label is in the class list it was built from")
    });

    Ok((codes, classes))
}

/// Count how many samples carry each label.
///
/// The sorted class order matches the numbering that [`label_encode`] assigns.
///
/// # Parameters
///
/// - `labels` - The per-sample labels to count.
///
/// # Returns
///
/// - `Vec<(T, usize)>` - Each distinct class and its sample count, sorted by class.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::class_counts;
/// use ndarray::array;
///
/// let labels = array!["spam", "ham", "ham", "ham"];
/// assert_eq!(class_counts(&labels), vec![("ham", 3), ("spam", 1)]);
/// ```
pub fn class_counts<T: Clone + Ord>(labels: &Array1<T>) -> Vec<(T, usize)> {
    let mut sorted: Vec<T> = labels.iter().cloned().collect();
    sorted.sort_unstable();

    let mut counts: Vec<(T, usize)> = Vec::new();
    for label in sorted {
        match counts.last_mut() {
            Some((class, count)) if *class == label => *count += 1,
            _ => counts.push((label, 1)),
        }
    }

    counts
}

/// Column statistics for the transform `(value - center) / scale`.
///
/// Fit the scaler on training rows. Use [`apply_scaler`] with those statistics on later rows.
/// [`standardize`] uses the mean and standard deviation.
/// [`min_max_scale`] uses the minimum and range.
#[derive(Debug, Clone, PartialEq)]
pub struct Scaler {
    /// The value that [`apply_scaler`] subtracts from each entry in a column.
    pub center: Array1<f64>,
    /// The divisor for each column. The fitting functions use 1 for constant columns.
    pub scale: Array1<f64>,
}

/// Standardize the finite values in each column with its mean and population standard deviation.
///
/// A constant column uses a scale of 1 and its finite values map to 0.
///
/// # Parameters
///
/// - `features` - The numeric feature matrix, shape `(n_samples, n_features)`.
///
/// # Returns
///
/// - `(Array2<f64>, Scaler)` - The standardized matrix, and the fitted per-column
///   statistics to replay on later data with [`apply_scaler`].
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::standardize;
/// use ndarray::array;
///
/// let features = array![[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
/// let (scaled, scaler) = standardize(&features).unwrap();
///
/// assert_eq!(scaler.center, array![2.0, 20.0]);
/// assert_eq!(scaled[[1, 0]], 0.0); // the mean row maps to 0
/// assert!((scaled[[0, 0]] + scaled[[2, 0]]).abs() < 1e-12); // symmetric about it
/// ```
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `EmptyDataset` - If `features` has no rows or no columns.
pub fn standardize(features: &Array2<f64>) -> Result<(Array2<f64>, Scaler), DatasetError> {
    let scaler = fit_scaler(features.view(), |column| {
        let (sum, count) = finite_sum(column);
        if count == 0 {
            return (0.0, 1.0);
        }

        let mean = sum / count as f64;
        let variance = column
            .iter()
            .filter(|value| value.is_finite())
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / count as f64;

        (mean, variance.sqrt())
    })?;

    let scaled = apply_scaler(features, &scaler)?;

    Ok((scaled, scaler))
}

/// Rescale the finite values in each column to the `[0, 1]` range.
///
/// The transform is `(value - min) / (max - min)`.
/// A constant column uses a scale of 1 and its finite values map to 0.
///
/// # Parameters
///
/// - `features` - The numeric feature matrix, shape `(n_samples, n_features)`.
///
/// # Returns
///
/// - `(Array2<f64>, Scaler)` - The rescaled matrix, and the fitted per-column
///   statistics to replay on later data with [`apply_scaler`].
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::min_max_scale;
/// use ndarray::array;
///
/// let features = array![[1.0, -5.0], [3.0, 5.0]];
/// let (scaled, _scaler) = min_max_scale(&features).unwrap();
///
/// assert_eq!(scaled, array![[0.0, 0.0], [1.0, 1.0]]);
/// ```
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `EmptyDataset` - If `features` has no rows or no columns.
pub fn min_max_scale(features: &Array2<f64>) -> Result<(Array2<f64>, Scaler), DatasetError> {
    let scaler = fit_scaler(features.view(), |column| {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &value in column {
            if value.is_finite() {
                min = min.min(value);
                max = max.max(value);
            }
        }

        if min > max {
            return (0.0, 1.0);
        }

        (min, max - min)
    })?;

    let scaled = apply_scaler(features, &scaler)?;

    Ok((scaled, scaler))
}

/// Apply a fitted [`Scaler`] to a feature matrix.
///
/// This function preserves non-finite entries.
///
/// # Parameters
///
/// - `features` - The numeric feature matrix to transform, shape `(n_samples, n_features)`.
/// - `scaler` - Statistics from a previous [`standardize`] or [`min_max_scale`] call.
///
/// # Returns
///
/// - `Array2<f64>` - The transformed matrix, with the same shape as `features`.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::{apply_scaler, standardize};
/// use ndarray::array;
///
/// let train = array![[1.0], [2.0], [3.0]];
/// let (_scaled_train, scaler) = standardize(&train).unwrap();
///
/// // Apply the training statistics to the test rows.
/// let test = array![[2.0], [4.0]];
/// let scaled_test = apply_scaler(&test, &scaler).unwrap();
/// assert_eq!(scaled_test[[0, 0]], 0.0); // 2.0 was the training mean
/// ```
///
/// # Panics
///
/// Panics if `scaler.scale` has fewer entries than `scaler.center` after the column count check passes.
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `LengthMismatch` - If the column count differs from `scaler.center.len()`.
pub fn apply_scaler(features: &Array2<f64>, scaler: &Scaler) -> Result<Array2<f64>, DatasetError> {
    if features.ncols() != scaler.center.len() {
        return Err(DatasetError::length_mismatch(
            MODULE_NAME,
            "scaler columns",
            scaler.center.len(),
            features.ncols(),
        ));
    }

    let mut scaled = features.clone();
    for (column_index, mut column) in scaled.columns_mut().into_iter().enumerate() {
        let center = scaler.center[column_index];
        let scale = scaler.scale[column_index];

        for value in column.iter_mut() {
            if value.is_finite() {
                *value = (*value - center) / scale;
            }
        }
    }

    Ok(scaled)
}

/// One-hot encode a matrix of categorical string features.
///
/// Create an indicator column for each distinct value in a source column.
/// Each row gets `1.0` for its value and `0.0` for the other values of that source column.
/// The output keeps source column order and sorts the values within each source column.
/// The output names use `<column>=<value>`.
/// If `column_names` is absent, the source names start at `column_0`.
///
/// # Parameters
///
/// - `categorical` - The categorical matrix, shape `(n_samples, n_features)`.
/// - `column_names` - Optional names for the source columns, used to build the
///   output names. Supply 1 name per column.
///
/// # Returns
///
/// - `(Array2<f64>, Vec<String>)` - The indicator matrix, shape
///   `(n_samples, total_levels)`, and 1 name per output column.
///
/// # Examples
///
/// ```rust
/// use dataset_ml::preprocessing::one_hot_encode;
/// use ndarray::array;
///
/// let categorical = array![
///     ["male".to_string(), "S".to_string()],
///     ["female".to_string(), "C".to_string()],
///     ["male".to_string(), "C".to_string()],
/// ];
/// let (encoded, names) = one_hot_encode(&categorical, Some(&["sex", "port"])).unwrap();
///
/// assert_eq!(names, vec!["sex=female", "sex=male", "port=C", "port=S"]);
/// assert_eq!(encoded.row(0).to_vec(), vec![0.0, 1.0, 0.0, 1.0]); // male, S
/// ```
///
/// # Errors
///
/// - `DatasetError::DataFormatError` with `EmptyDataset` - If `categorical` has no rows or no columns.
/// - `DatasetError::DataFormatError` with `LengthMismatch` - If supplied names do not match the column count.
///
/// # Performance
///
/// The function allocates a dense matrix with `n_samples * total_levels` values.
pub fn one_hot_encode(
    categorical: &Array2<String>,
    column_names: Option<&[&str]>,
) -> Result<(Array2<f64>, Vec<String>), DatasetError> {
    let n_samples = categorical.nrows();
    let n_columns = categorical.ncols();

    if n_samples == 0 || n_columns == 0 {
        return Err(DatasetError::empty_dataset(MODULE_NAME));
    }
    if let Some(names) = column_names
        && names.len() != n_columns
    {
        return Err(DatasetError::length_mismatch(
            MODULE_NAME,
            "column_names",
            n_columns,
            names.len(),
        ));
    }

    // Count distinct values before allocating the output matrix.
    let mut levels_per_column: Vec<Vec<&String>> = Vec::with_capacity(n_columns);
    for column_index in 0..n_columns {
        let mut levels: Vec<&String> = categorical.column(column_index).into_iter().collect();
        levels.sort_unstable();
        levels.dedup();
        levels_per_column.push(levels);
    }

    let total_levels: usize = levels_per_column.iter().map(Vec::len).sum();

    let mut names = Vec::with_capacity(total_levels);
    for (column_index, levels) in levels_per_column.iter().enumerate() {
        let column_name = match column_names {
            Some(supplied) => supplied[column_index].to_string(),
            None => format!("column_{column_index}"),
        };
        for level in levels {
            names.push(format!("{column_name}={level}"));
        }
    }

    let mut encoded = Array2::<f64>::zeros((n_samples, total_levels));
    let mut offset = 0;
    for (column_index, levels) in levels_per_column.iter().enumerate() {
        for row in 0..n_samples {
            let value = &categorical[[row, column_index]];
            let level_index = levels
                .binary_search(&value)
                .expect("every value is in the level list it was built from");
            encoded[[row, offset + level_index]] = 1.0;
        }
        offset += levels.len();
    }

    Ok((encoded, names))
}

/// Reject a ratio that is not a finite fraction.
fn validate_ratio(ratio: f64) -> Result<(), DatasetError> {
    if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
        return Err(DatasetError::ValidationError(format!(
            "[{MODULE_NAME}] test_ratio must be a finite value in 0.0..=1.0, got {ratio}"
        )));
    }

    Ok(())
}

/// Get the test sample count. Each set gets at least 1 sample when `n` is at least 2.
fn test_size(n: usize, ratio: f64) -> usize {
    let requested = (n as f64 * ratio).round() as usize;

    requested.clamp(usize::from(n > 1), n.saturating_sub(1))
}

/// Sum and count the finite values in a column.
fn finite_sum(column: &ndarray::ArrayView1<f64>) -> (f64, usize) {
    column
        .iter()
        .filter(|value| value.is_finite())
        .fold((0.0, 0), |(sum, count), value| (sum + value, count + 1))
}

/// Build a [`Scaler`] by applying `statistics` to every column of `features`.
///
/// The closure returns `(center, scale)` for each column.
/// Use 1 for any scale that is zero, negative, or NaN.
fn fit_scaler(
    features: ArrayView2<f64>,
    statistics: impl Fn(&ndarray::ArrayView1<f64>) -> (f64, f64),
) -> Result<Scaler, DatasetError> {
    if features.nrows() == 0 || features.ncols() == 0 {
        return Err(DatasetError::empty_dataset(MODULE_NAME));
    }

    let mut center = Vec::with_capacity(features.ncols());
    let mut scale = Vec::with_capacity(features.ncols());

    for column in features.columns() {
        let (column_center, column_scale) = statistics(&column);
        center.push(column_center);
        scale.push(if column_scale > 0.0 {
            column_scale
        } else {
            1.0
        });
    }

    Ok(Scaler {
        center: Array1::from_vec(center),
        scale: Array1::from_vec(scale),
    })
}
