//! Built-in dataset loaders for machine learning.
//!
//! Each loader uses [`dataset_core::Dataset`] to cache a [`Table`] of named, typed columns.
//! On the first load, the loader checks for local files and downloads them if necessary.
//! It verifies source files with SHA-256 and parses them into the table.
//! Later calls use the cached table.
//!
//! # Features
//!
//! - `dataset` enables the built-in loaders and `DOWNLOAD_RETRIES`.
//! - `preprocessing` enables seeded splits, feature scaling, one-hot encoding, and label encoding.
//!
//! Both features are on by default.
//! The [`table`] and [`traits`] modules are available with any feature selection.
//! Use [`MlDataset`] for common loader operations, including cache inspection and sample counts.
//!
//! # Examples
//!
//! This example needs the `dataset` feature.
//!
//! ```no_run
//! # #[cfg(feature = "dataset")]
//! # {
//! use dataset_ml::Iris;
//!
//! let iris = Iris::new("./data");
//! let table = iris.data().unwrap();
//!
//! let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();
//! assert_eq!(features.shape(), &[150, 4]);
//!
//! let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();
//! assert_eq!(species.len(), 150);
//! # }
//! ```
//!
//! This example needs the `dataset` and `preprocessing` features.
//!
//! ```no_run
//! # #[cfg(all(feature = "dataset", feature = "preprocessing"))]
//! # {
//! use dataset_ml::preprocessing::{standardize, stratified_split};
//! use dataset_ml::traits::MlDataset;
//! use dataset_ml::Iris;
//! use ndarray::Axis;
//!
//! let iris = Iris::new("./data");
//! let table = iris.data().unwrap();
//!
//! let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();
//! let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();
//!
//! // Split by species to preserve class proportions.
//! let (train, test) = stratified_split(species.as_slice().unwrap(), 0.2, 42).unwrap();
//! let (scaled_train, scaler) = standardize(&features.select(Axis(0), &train)).unwrap();
//!
//! assert_eq!(scaled_train.nrows(), 120);
//! assert_eq!(iris.n_samples().unwrap(), 150); // from the `MlDataset` trait
//! # }
//! ```

/// The maximum number of retries after the first download attempt.
///
/// [`download_to_with_retries`](dataset_core::download_to_with_retries) waits 500 ms before the
/// first retry and 1 s before the second retry.
#[cfg(feature = "dataset")]
pub const DOWNLOAD_RETRIES: u32 = 2;

/// Built-in dataset loaders and information about their sources and columns.
#[cfg(feature = "dataset")]
pub mod dataset;

/// Seeded splits, feature scaling, and categorical encoding.
#[cfg(feature = "preprocessing")]
pub mod preprocessing;

/// Tables and their named, typed columns.
pub mod table;

/// The [`traits::MlDataset`] trait for common loader operations.
pub mod traits;

#[cfg(feature = "dataset")]
pub use dataset::{
    abalone::Abalone, adult::Adult, bank_marketing::BankMarketing,
    banknote_authentication::BanknoteAuthentication,
    bike_sharing::bike_sharing_daily::BikeSharingDaily,
    bike_sharing::bike_sharing_hourly::BikeSharingHourly, boston_housing::BostonHousing,
    breast_cancer::BreastCancer, california_housing::CaliforniaHousing,
    car_evaluation::CarEvaluation, covtype::Covtype, diabetes::Diabetes, digits::Digits,
    fashion_mnist::FashionMnist, heart_disease::HeartDisease, ionosphere::Ionosphere, iris::Iris,
    kddcup99::Kddcup99, letter_recognition::LetterRecognition, linnerud::Linnerud, mnist::Mnist,
    movie_review_polarity::MovieReviewPolarity, movielens_100k::MovieLens100k, mushroom::Mushroom,
    newsgroups20::Newsgroups20, palmer_penguins::PalmerPenguins,
    sentiment_sentences::SentimentSentences, sms_spam::SmsSpam, spambase::Spambase,
    titanic::Titanic, wholesale_customers::WholesaleCustomers,
    wine_quality::red_wine_quality::RedWineQuality,
    wine_quality::white_wine_quality::WhiteWineQuality, wine_recognition::WineRecognition,
    youtube_spam::YoutubeSpam,
};
pub use table::{Column, ColumnData, Table};
pub use traits::MlDataset;
