//! Built-in dataset loaders.
//!
//! These loaders parse built-in data sources into a [`crate::Table`].
//! The source can contain delimited text, documents, or binary IDX images.
//! On the first load, a loader finds or downloads the source and checks its SHA-256 hash.
//! It parses the source and stores the table in memory for later use.
//!
//! The crate root re-exports each loader type. For example, [`crate::Iris`]
//! and [`crate::dataset::iris::Iris`] name the same type.
//!
//!
//! This module needs the `dataset` feature, which is on by default.
//!
//! # Datasets
//!
//! | Module | Samples | Features | Task Type |
//! |--------|---------|----------|-----------|
//! | [`crate::dataset::abalone`] | 4,177 | 8 | Regression |
//! | [`crate::dataset::adult`] | 32,561 | 14 | Classification |
//! | [`crate::dataset::bank_marketing`] | 45,211 | 16 | Classification |
//! | [`crate::dataset::banknote_authentication`] | 1,372 | 4 | Classification |
//! | [`bike_sharing_hourly`](crate::dataset::bike_sharing::bike_sharing_hourly) | 17,379 | 12 | Regression (multi-output) |
//! | [`bike_sharing_daily`](crate::dataset::bike_sharing::bike_sharing_daily) | 731 | 11 | Regression (multi-output) |
//! | [`crate::dataset::iris`] | 150 | 4 | Classification |
//! | [`crate::dataset::breast_cancer`] | 569 | 30 | Classification |
//! | [`crate::dataset::boston_housing`] | 506 | 13 | Regression |
//! | [`crate::dataset::california_housing`] | 20,640 | 8 | Regression |
//! | [`crate::dataset::car_evaluation`] | 1,728 | 6 | Classification |
//! | [`crate::dataset::covtype`] | 581,012 | 54 | Classification |
//! | [`crate::dataset::diabetes`] | 442 | 10 | Regression |
//! | [`crate::dataset::digits`] | 1,797 | 64 | Classification |
//! | [`crate::dataset::fashion_mnist`] | 60,000 / 10,000 / 70,000 | 784 (28 x 28 pixels) | Classification (10 classes) |
//! | [`crate::dataset::heart_disease`] | 303 | 13 | Classification |
//! | [`crate::dataset::ionosphere`] | 351 | 34 | Classification |
//! | [`crate::dataset::kddcup99`] | 494,021 / 4,898,431 | 41 | Classification |
//! | [`crate::dataset::letter_recognition`] | 20,000 | 16 | Classification (26 classes) |
//! | [`crate::dataset::linnerud`] | 20 | 3 | Regression (multi-output) |
//! | [`crate::dataset::mnist`] | 60,000 / 10,000 / 70,000 | 784 (28 x 28 pixels) | Classification (10 classes) |
//! | [`crate::dataset::movielens_100k`] | 100,000 ratings | user and movie IDs | Recommendation |
//! | [`crate::dataset::mushroom`] | 8,124 | 22 | Classification |
//! | [`crate::dataset::spambase`] | 4,601 | 57 | Classification |
//! | [`crate::dataset::titanic`] | 891 | 10 | Classification |
//! | [`crate::dataset::palmer_penguins`] | 344 | 6 | Classification |
//! | [`crate::dataset::sms_spam`] | 5,574 | text | Classification |
//! | [`crate::dataset::wholesale_customers`] | 440 | 8 | Clustering (no target) |
//! | [`crate::dataset::wine_recognition`] | 178 | 13 | Classification |
//! | [`red_wine_quality`](crate::dataset::wine_quality::red_wine_quality) | 1,599 | 11 | Regression |
//! | [`white_wine_quality`](crate::dataset::wine_quality::white_wine_quality) | 4,898 | 11 | Regression |
//! | [`crate::dataset::youtube_spam`] | 1,956 | text | Classification |
//! | [`crate::dataset::sentiment_sentences`] | 3,000 | text | Classification |
//! | [`crate::dataset::newsgroups20`] | 11,314 / 7,532 / 18,846 | text | Classification |
//! | [`crate::dataset::movie_review_polarity`] | 2,000 | text | Classification |
//!
//! Each module documents its own source and column layout.

/// Shared parser for IDX image and label files.
mod idx;

/// Abalone age regression dataset.
pub mod abalone;

/// Adult Census Income classification dataset.
pub mod adult;

/// Bank Marketing term deposit classification dataset.
pub mod bank_marketing;

/// Banknote Authentication classification dataset.
pub mod banknote_authentication;

/// Capital Bikeshare rental counts by hour and day.
pub mod bike_sharing;

/// Boston Housing regression dataset.
pub mod boston_housing;

/// Breast Cancer Wisconsin diagnostic dataset.
pub mod breast_cancer;

/// California Housing regression dataset.
pub mod california_housing;

/// Car Evaluation classification dataset.
pub mod car_evaluation;

/// Forest Cover Type classification dataset.
pub mod covtype;

/// Diabetes disease progression regression dataset.
pub mod diabetes;

/// Optical Recognition of Handwritten Digits dataset.
pub mod digits;

/// Fashion-MNIST garment image dataset.
pub mod fashion_mnist;

/// Cleveland Heart Disease classification dataset.
pub mod heart_disease;

/// Ionosphere radar return classification dataset.
pub mod ionosphere;

/// Iris flower classification dataset.
pub mod iris;

/// KDD Cup 1999 network intrusion dataset.
pub mod kddcup99;

/// Letter Recognition classification dataset.
pub mod letter_recognition;

/// Linnerud exercise and physiological measurements.
pub mod linnerud;

/// Cornell Movie Review Polarity dataset.
pub mod movie_review_polarity;

/// MNIST handwritten digit image dataset.
pub mod mnist;

/// MovieLens 100K movie ratings dataset.
pub mod movielens_100k;

/// Mushroom edibility classification dataset.
pub mod mushroom;

/// 20 Newsgroups text classification dataset.
pub mod newsgroups20;

/// Palmer Penguins measurements and species labels.
pub mod palmer_penguins;

/// Sentiment Labelled Sentences dataset.
pub mod sentiment_sentences;

/// SMS Spam Collection dataset.
pub mod sms_spam;

/// Spambase email classification dataset.
pub mod spambase;

/// Titanic passenger survival dataset.
pub mod titanic;

/// Wholesale Customers spending dataset.
pub mod wholesale_customers;

/// Red and white Wine Quality regression datasets.
pub mod wine_quality;

/// Wine Recognition cultivar classification dataset.
pub mod wine_recognition;

/// YouTube Spam Collection dataset.
pub mod youtube_spam;
