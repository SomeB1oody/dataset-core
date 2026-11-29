# Changelog for `dataset-ml`

`dataset-ml` provides loaders for common machine learning datasets.
It also provides the `table`, `preprocessing`, and `traits` modules.
See the [repository](https://github.com/SomeB1oody/dataset-core) for more information.

## [0.5.0] - 2026-08-13

### Changed

- **Breaking:** Each loader returns a `Table` in place of a tuple of arrays. Each `Column` has a name and a `ColumnData` value of type `Numeric`, `Integer`, `String`, or `Bytes`. `Table::new` rejects empty tables, columns of different lengths, and repeated names.
- **Breaking:** Removed the per-array accessors. These were `features()`, `labels()`, `targets()`, `texts()`, `sources()`, `dates()`, `images()`, `users()`, `items()`, `ratings()`, and `timestamps()`. The common loader methods are now `new`, `data`, `get_data`, `get_data_mut`, `into_data`, and `take_data`. Some loaders also provide subset constructors.
- **Breaking:** Removed `NumSamples` from `traits` and the crate root. Removed the `MlDataset::Data` associated type. `MlDataset` names `Table` directly and reads the sample count from it.
- Moved loader modules under `dataset`. For example, `dataset_ml::iris::Iris` moved to `dataset_ml::dataset::iris::Iris`. The crate root still re-exports the loader types, including `dataset_ml::Iris`.
- Store categorical strings without converting them to numeric codes. Callers can choose how to encode them.

### Added

- The `table` module is available with any set of features. The crate root re-exports `Table`, `Column`, and `ColumnData`. `Table` provides `name`, `n_samples`, `n_columns`, `columns`, `columns_mut`, `names`, `column`, `column_mut`, and `numeric_matrix`. `numeric_matrix` allocates a matrix in the requested column order. It returns `ColumnTypeMismatch` for a string column.
- Column-name constants on the loaders. `FEATURE_NAMES` lists the inputs where a loader defines them. `TARGET` names 1 label column. `TARGET_NAMES` lists multiple label columns. Unlabeled datasets use neither target constant. You can look up any column by name.
- `Covtype::CLASS_NAMES` lists the names of the 7 cover types. The codes start at `1`. Subtract `1` from the code to get the array index.
- **MovieLens 100K** (GroupLens, Harper and Konstan 2015): 100,000 ratings from 943 users for 1,682 movies. The ratings span September 1997 to April 1998. `MovieLens100k::N_USERS` and `N_ITEMS` give the identifier counts. Both identifiers start at `1`. The loader reads only `u.data`. GroupLens permits research use under separate terms. These terms prohibit redistribution and require permission for commercial use.
- **Wholesale Customers** (UCI, Cardoso 2013): annual spending for 440 clients of a Portuguese wholesale distributor. Each row includes spending in 6 product categories, a sales channel, and a region. The loader has no target constant because the dataset has no target.
- **Fashion-MNIST** (Zalando, Xiao et al. 2017): 70,000 grayscale clothing images with 28 x 28 pixels each. The training partition contains 60,000 images. The test partition contains 10,000 images. Use `new`, `new_test`, or `new_all` to select a subset. The classes have equal counts within each partition. `FashionMnist::CLASS_NAMES` names each class code. The `fashion-` cache filename prefix lets Fashion-MNIST and MNIST share a storage directory. The source uses the MIT License.
- **MNIST** (LeCun et al. 1998): 70,000 grayscale digit images with 28 x 28 pixels each. The training partition contains 60,000 images. The test partition contains 10,000 images. Use `new`, `new_test`, or `new_all` to select a subset. The loader reads 4 gzip files in the binary IDX format. The `pixels` column stores `ColumnData::Bytes` with shape `(n_samples, 784)`. A view with shape `(n_samples, 28, 28)` can read the pixels without copying them.
- **Bike Sharing** (UCI, Fanaee-T 2013): Capital Bikeshare rental counts in Washington, D.C., for 2011 and 2012. The same ZIP archive supplies the weather, calendar data, and counts for both loaders. `BikeSharingHourly` has 17,379 rows and 12 features. `BikeSharingDaily` has 731 rows and 11 features and omits `hr`. Each loader caches a separate CSV file. Both use `casual`, `registered`, and `cnt` as targets. The `cnt` value is the sum of the other 2 counts. The `dteday` column and row order support a split by date.
- The default features are `dataset` and `preprocessing`. `dataset` enables the loaders, their crate-root re-exports, and `DOWNLOAD_RETRIES`. It enables the optional `csv`, `serde`, and `tempfile` dependencies. `preprocessing` enables its module without adding dependencies. With `dataset` off, the direct dependencies are `dataset-core` and `ndarray`. The `table` and `traits` modules stay available when both features are off.

### Testing

- Loader tests check column names, name constants, and `ColumnData` variants. They also check sample counts and record values.
- Each integration test file checks its feature at compile time. A disabled feature leaves that test binary with zero tests.

## [0.4.0] - 2026-08-02

### Added

- All loaders implement `traits::MlDataset`. The crate root re-exports it as `dataset_ml::MlDataset`. It adds `invalidate`, `is_loaded`, `storage_dir`, and `n_samples`. Its accessors are `load`, `load_mut`, `peek`, and `unload`. These names avoid conflicts with the inherent loader methods. `NumSamples` supplies the sample count for array pairs and triples.
- The `preprocessing` module adds no dependencies. Its seeded SplitMix64 shuffle gives the same splits across platforms. The split functions are `train_test_split`, `stratified_split`, `k_fold_indices`, and `shuffled_indices`. They return row indices to keep parallel arrays aligned. The scaling functions are `standardize`, `min_max_scale`, and `apply_scaler`. The scalers use finite values for statistics and preserve `NaN` entries. The module also provides `Scaler`, `one_hot_encode`, `label_encode`, and `class_counts`.
- **Spambase** (UCI, 1999): 4,601 emails with 57 numeric features. The labels are `ham` for 2,788 emails and `spam` for 1,813 emails. The source is a ZIP archive.
- **Letter Recognition** (UCI, 1991): 20,000 samples, 16 integer features, and 26 capital-letter classes. The loader stores the labels as `Array1<char>`. The source is a ZIP archive.
- **Banknote Authentication** (UCI, 2012): 1,372 samples, 4 continuous features, and a raw `0` or `1` target. The source is a ZIP archive.
- `DOWNLOAD_RETRIES` sets the shared download retry limit to 2 extra attempts.

### Changed

- Loaders use `download_to_with_retries` with `DOWNLOAD_RETRIES` extra attempts for temporary download failures.
- Made `wine_quality::WineData` public so the wine loaders can use it as `MlDataset::Data`. Its definition stayed the same.

### Testing

- Added 27 preprocessing tests that run without network access and 6 trait tests.
- Switched the shared test helpers to `verify_sha256` from `dataset-core`. Removed the `sha2` development dependency.

## [0.3.0] - 2026-07-12

### Added

The new text loaders provide `texts()` in place of `features()`.

- **SMS Spam** (UCI, 2011): 5,574 messages with `ham` or `spam` labels. This was the first text loader.
- **YouTube Spam** (UCI, 2017): 1,956 comments with `ham` or `spam` labels. The loader combines 5 CSV files.
- **Sentiment Labelled Sentences** (UCI, 2015): 3,000 sentences from Amazon, IMDb, and Yelp. The labels are `positive` and `negative`. The loader returns a triple and provides `sources()`.
- **20 Newsgroups** (bydate): about 18,846 posts across 20 groups. This was the first `.tar.gz` source. The loader decodes text as Latin-1. Use `new`, `new_test`, or `new_all` to select a subset.
- **Movie Review Polarity** (Pang and Lee, 2004): 2,000 reviews with `positive` or `negative` labels.

The release also adds tabular loaders.

- **Digits** (scikit-learn `load_digits`): 1,797 samples, 64 pixel features, and labels from `0` to `9`. This was the first ZIP source and the first loader with `u8` labels.
- **Linnerud** (scikit-learn): 20 samples, 3 features, and 3 regression targets. This was the first loader with an `Array2<f64>` target.
- **Covtype** (scikit-learn `fetch_covtype`): 581,012 samples, 54 features, and 7 cover types. This was the first gzip source.
- **KDD Cup 1999**: 41 mixed features and 23 network connection classes. `new` selects the 10% subset with 494,021 samples. `new_full` selects the full set with 4,898,431 samples.
- **Adult / Census Income** (UCI, 1996): 32,561 samples and 14 mixed features. The labels are `<=50K` and `>50K`.
- **Bank Marketing** (UCI, 2012): 45,211 samples, 16 mixed features, and `yes` or `no` labels. The source is a ZIP archive.
- **Mushroom** (UCI, 1987): 8,124 samples, 22 categorical features, and edible or poisonous labels. This was the first loader with only categorical features.
- **Ionosphere** (UCI, 1989): 351 samples, 34 continuous features, and `good` or `bad` labels.
- **Car Evaluation** (UCI, 1988): 1,728 samples, 6 categorical features, and 4 classes.
- **Heart Disease (Cleveland)** (UCI, 1988): 303 samples, 13 numeric features, and diagnosis codes from `0` to `4`. The loader maps missing feature values from `?` to `NaN`.
- **Abalone** (UCI, 1994): 4,177 samples and 8 mixed features. This was the first regression loader with mixed features. Its target is `rings`.

### Changed

- **Breaking:** Replaced Pima Indians Diabetes in `diabetes::Diabetes` with the dataset from scikit-learn's `load_diabetes`. The original classification dataset had 768 samples and 8 features. The new regression dataset has 442 samples and 10 standardized features. The label accessor changed from `labels()` to `targets()`.

## [0.2.0] - 2026-06-05

### Added

- **Breast Cancer Wisconsin (Diagnostic)** (UCI): 569 samples, 30 numeric features, and `malignant` or `benign` labels.
- **Wine Recognition** (scikit-learn `load_wine`): 178 samples, 13 numeric features, and 3 cultivars. The Wine Quality datasets have regression targets.
- **Palmer Penguins**: 344 samples, 2 categorical features, 5 numeric features, and 3 species. The loader maps `NA` to `NaN` for numeric columns and to an empty string for text columns.
- **California Housing**: 20,640 samples, 8 numeric features, and the regression target `MedHouseVal`. It uses the derived features from scikit-learn as an alternative to Boston Housing.
- Added `into_data` and `take_data` to move owned arrays without cloning them. Added `get_data` and `get_data_mut` to borrow the cache without triggering a load.

### Changed

- Updated each loader to pass its load function when it creates a `Dataset<XData, DatasetError>`. This change to construction kept the existing public API.
- Replaced manual CSV field parsing and column count checks with positional `#[derive(Deserialize)]` records. Added `serde` as a direct dependency.
- `data()` returns a reference to the cached tuple in place of a tuple of references. Added aliases such as `IrisData` and `TitanicData` for the tuple types.

## [0.1.0] - 2026-05-27

### Added

- Released `dataset-ml` as a separate crate. In `dataset-core` 0.1.x, the `datasets` feature enabled these loaders.
- The initial loaders were `Iris`, `BostonHousing`, `Diabetes`, `Titanic`, `RedWineQuality`, and `WhiteWineQuality`.

### Migration from `dataset-core` 0.1.x with the `datasets` feature

| Old path (`dataset-core` 0.1.x) | New path (`dataset-ml` 0.1.0) |
|-------------------------------|------------------------------|
| `dataset_core::datasets::iris::Iris` | `dataset_ml::iris::Iris` |
| `dataset_core::datasets::boston_housing::BostonHousing` | `dataset_ml::boston_housing::BostonHousing` |
| `dataset_core::datasets::diabetes::Diabetes` | `dataset_ml::diabetes::Diabetes` |
| `dataset_core::datasets::titanic::Titanic` | `dataset_ml::titanic::Titanic` |
| `dataset_core::datasets::wine_quality::red_wine_quality::RedWineQuality` | `dataset_ml::wine_quality::red_wine_quality::RedWineQuality` |
| `dataset_core::datasets::wine_quality::white_wine_quality::WhiteWineQuality` | `dataset_ml::wine_quality::white_wine_quality::WhiteWineQuality` |

## History before the split

The project first developed these loaders in `dataset-core` 0.1.x.

- Added loaders for Iris, Diabetes, Boston Housing, Titanic, and Wine Quality.
- Replaced the bundled data with downloads that use SHA-256 checks.
- Moved lazy loading and caching to the `Dataset` container.
- Replaced manual CSV parsing with the `csv` crate.
- Split Wine Quality into separate red and white datasets. Added tests for values and consistency.
