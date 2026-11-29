简体中文 | [English](https://github.com/SomeB1oody/dataset-core/blob/master/crates/dataset-ml/README.md)

# dataset-ml

`dataset-ml` 使用 [`dataset-core`](https://crates.io/crates/dataset-core) 加载常见的机器学习数据集。

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/) [![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/) [![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE) [![crates.io](https://img.shields.io/crates/v/dataset-ml.svg)](https://crates.io/crates/dataset-ml)

[![CI](https://img.shields.io/github/actions/workflow/status/SomeB1oody/dataset-core/ci.yml?branch=master&label=CI)](https://github.com/SomeB1oody/dataset-core/actions/workflows/ci.yml)

## 概述

首次请求数据时，如果存储目录中没有有效副本，加载器会下载数据源。
遇到部分临时网络故障时，加载器会重试。
加载器使用固定的 SHA-256 哈希值校验数据源。

加载器将数据解析成有名称和类型的列。
它使用 `dataset_core::Dataset<T, E>` 将生成的 `Table` 缓存在内存中。
后续调用可直接借用该表，无需访问文件。

[`preprocessing`](#预处理) 模块提供行划分、特征缩放、独热编码和标签编码。
[`traits`](#mldataset-trait) 模块提供通用的加载器接口。

## 安装

```toml
[dependencies]
dataset-ml = "0.5"
```

## 特性开关

| 特性 | 默认 | 启用内容 |
|------|------|----------|
| `dataset` | 是 | 内置加载器、它们在 crate 根部的重新导出，以及 `DOWNLOAD_RETRIES`。 |
| `preprocessing` | 是 | 带随机种子的划分、特征缩放、独热编码和标签编码。 |

`table` 和 `traits` 模块始终可用。
关闭这 2 个特性后，仍可使用 `Table` 并实现 `MlDataset`。

如只需内置加载器，请关闭默认特性并选择 `dataset`。

```toml
[dependencies]
dataset-ml = { version = "0.5", default-features = false, features = ["dataset"] }
```

关闭 `dataset` 后，直接依赖只剩 `dataset-core` 和 `ndarray`。

## 数据集

[docs.rs 上的数据集总览](https://docs.rs/dataset-ml/latest/dataset_ml/dataset/index.html#datasets) 列出每个数据集的样本数、特征数和任务类型。

## 用法

```rust
use dataset_ml::Iris;

fn main() {
    let iris = Iris::new("./data");

    // Load the table on first access.
    let table = iris.data().unwrap();

    assert_eq!(table.n_samples(), 150);
    assert_eq!(table.n_columns(), 5);

    // Build a matrix from the feature columns.
    let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();
    assert_eq!(features.shape(), &[150, 4]);

    // Read the species column by name.
    let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();
    assert_eq!(species[0], "setosa");
}
```

每个加载器都提供以下 6 个方法。

- `new(storage_dir)` 创建加载器，无需访问文件。部分加载器还提供 `new_test`、`new_all` 或 `new_full` 来选择子集。
- `data()` 按需加载表并返回共享引用。
- `get_data()` 和 `get_data_mut()` 借用缓存中的表，无需触发加载。
- `into_data()` 和 `take_data()` 按需加载表，再将其从缓存中移出。`into_data()` 消耗加载器。`take_data()` 保留加载器供后续使用。

## `Table`

每个加载器都返回一个 `Table`。每个 `Column` 都有名称和 `ColumnData` 值。

`Table::new` 检查以下条件。

- 表至少有 1 列和 1 个样本。
- 每列包含相同数量的样本。
- 各列的名称不同。

| `ColumnData` | 每个样本的数据 |
|--------------|----------------|
| `Numeric` | 1 个 `f64` 值。部分加载器用 `NaN` 表示缺失值。 |
| `Integer` | 1 个 `i64` 值。 |
| `String` | 1 个字符串。加载器可以将源数据中的代码转换成易读的标签。 |
| `Bytes` | 1 行固定宽度的 `u8` 值，例如图像像素。 |

大多数加载器通过 `FEATURE_NAMES` 列出特征列。
有标签的加载器用 `TARGET` 表示 1 个标签，用 `TARGET_NAMES` 表示多个标签。
可通过列名直接读取任意列。

```rust
use dataset_ml::Iris;

fn main() {
    let iris = Iris::new("./data");
    let table = iris.data().unwrap();

    // Print the name and type of each column.
    for column in table.columns() {
        println!("{} {}", column.name(), column.data().kind());
    }

    // Build a matrix from the feature columns.
    let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();

    assert_eq!(features.shape(), &[150, 4]);

    // Choose the column order for the matrix.
    let petals = table.numeric_matrix(&["petal_width", "petal_length"]).unwrap();

    assert_eq!(petals.shape(), &[150, 2]);

    // Read the species names as strings.
    let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();
    assert_eq!(species.len(), 150);
}
```

`numeric_matrix` 按请求的列顺序创建新矩阵。
它将整数值转换为 `f64`，并将每行字节展开为数值列。
如果请求的列包含字符串，该方法会返回错误。

## `MlDataset` trait

所有内置加载器都实现 `dataset_ml::traits::MlDataset`。
通过该 trait，可让多种加载器共用同一段代码。

```rust
use dataset_ml::traits::MlDataset;
use dataset_ml::{Iris, SmsSpam};

fn describe<D: MlDataset>(dataset: &D) -> String {
    format!("{} ({} samples)", D::NAME, dataset.n_samples().unwrap())
}

fn main() {
    println!("{}", describe(&Iris::new("./data")));     // iris (150 samples)
    println!("{}", describe(&SmsSpam::new("./data")));  // sms_spam (5574 samples)
}
```

| 方法 | 描述 |
|------|------|
| `load()` / `load_mut()` | 按需加载并借用表。用 `load_mut()` 原地修改表。 |
| `peek()` | 借用缓存中的表，无需触发加载。 |
| `unload()` | 如果缓存中有表，则将其移出并返回。 |
| `n_samples()` | 按需加载并返回样本数。 |
| `is_loaded()` / `storage_dir()` | 检查缓存状态或读取存储路径，无需触发加载。 |
| `invalidate()` | 清除内存中的缓存。 |

该 trait 与加载器的方法使用同一个缓存。

## 预处理

使用 `dataset_ml::preprocessing` 准备模型的输入。
输入和随机种子相同时，划分结果相同。
`preprocessing` 特性不会增加依赖。
以下示例使用 `ndarray::Axis`。运行示例前，请将 `ndarray = "0.17"` 添加到 Cargo 依赖中。

```rust
use dataset_ml::preprocessing::{apply_scaler, label_encode, standardize, stratified_split};
use dataset_ml::Iris;
use ndarray::Axis;

fn main() {
    let iris = Iris::new("./data");
    let table = iris.data().unwrap();

    let features = table.numeric_matrix(&Iris::FEATURE_NAMES).unwrap();
    let species = table.column(Iris::TARGET).unwrap().as_string().unwrap();

    // Keep the species proportions close in both sets.
    let (train, test) = stratified_split(species.as_slice().unwrap(), 0.2, 42).unwrap();

    // Fit the scaler on the training rows.
    let (train_x, scaler) = standardize(&features.select(Axis(0), &train)).unwrap();
    // Apply the same scaler to the test rows.
    let test_x = apply_scaler(&features.select(Axis(0), &test), &scaler).unwrap();
    let (train_codes, classes) = label_encode(&species.select(Axis(0), &train)).unwrap();

    assert_eq!(train_x.nrows(), 120);
    assert_eq!(test_x.nrows(), 30);
    assert_eq!(train_codes.len(), 120);
    assert_eq!(classes.len(), 3);
}
```

| 函数 | 用途 |
|------|------|
| `train_test_split(n, ratio, seed)` | 打乱行索引，并划分成训练集和测试集。 |
| `stratified_split(labels, ratio, seed)` | 按类别划分行索引，使各类别的占比接近原始占比。 |
| `k_fold_indices(n, k, seed)` | 返回 `k` 对训练和验证索引。每行恰好用于验证 1 次。 |
| `shuffled_indices(n, seed)` | 根据随机种子打乱 `0..n`。 |
| `standardize` / `min_max_scale` | 缩放数值列并返回拟合好的 `Scaler`。 |
| `apply_scaler(features, &scaler)` | 将已有的缩放器应用于新数据行。 |
| `one_hot_encode(categorical, names)` | 将类别列展开为指示列。 |
| `label_encode(labels)` / `class_counts` | 从 `0..n_classes` 分配标签编码，或按类别统计样本数。 |

划分函数返回行索引。对特征和标签使用相同的索引，使数据行保持对齐。
通过 ndarray 的 `select(Axis(0), &indices)` 将选中的行复制到数组中。

缩放器只用有限值计算统计量，并保留 `NaN`。
例如，`Titanic`、`PalmerPenguins` 和 `HeartDisease` 中缺失的测量值在缩放后仍为 `NaN`。

## 性能考量

- 首次加载时，查找或下载数据源、校验 SHA-256 哈希值、解析记录，并缓存表。
- 后续调用 `data()` 会直接借用缓存的表，无需分配内存或访问文件。
- 每次调用 `numeric_matrix()` 都会分配一个矩阵。如果还需要使用矩阵，请保留结果。
- `take_data()` 和 `into_data()` 会移出表，无需克隆。`get_data_mut()` 可以原地修改缓存中的表。
- 如果存储目录中有有效副本，后续运行时无需联网即可加载数据。

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](../../LICENSE)。

## 作者

**SomeB1oody**（[stanyin64@gmail.com](mailto:stanyin64@gmail.com)）
