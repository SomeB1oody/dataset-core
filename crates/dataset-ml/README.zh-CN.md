简体中文 | [English](https://github.com/SomeB1oody/dataset-core/blob/master/crates/dataset-ml/README.md)

# dataset-ml

`dataset-ml` 使用 [`dataset-core`](https://crates.io/crates/dataset-core) 加载常见的机器学习数据集。

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/) 
[![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/) 
[![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE) 
[![crates.io](https://img.shields.io/crates/v/dataset-ml.svg)](https://crates.io/crates/dataset-ml)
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

## 预处理

使用 `dataset_ml::preprocessing` 准备模型的输入。
具体信息查看 [预处理模块](https://docs.rs/dataset-ml/latest/dataset_ml/preprocessing/index.html)。

## 性能考量

- 首次加载时，查找或下载数据源、校验 SHA-256 哈希值、解析记录，并缓存表。
- 后续调用 `data()` 会直接借用缓存的表，无需分配内存或访问文件。
- 每次调用 `numeric_matrix()` 都会分配一个矩阵。如果还需要使用矩阵，请保留结果。
- `take_data()` 和 `into_data()` 会移出表，无需克隆。`get_data_mut()` 可以原地修改缓存中的表。
- 如果存储目录中有有效副本，后续运行时无需联网即可加载数据。

## 许可证

本项目采用[MIT许可证](../../LICENSE)。
