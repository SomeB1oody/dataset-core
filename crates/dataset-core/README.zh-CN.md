简体中文 | [English](https://github.com/SomeB1oody/dataset-core/blob/master/crates/dataset-core/README.md)

# dataset-core

一个通用的、线程安全的数据集容器，支持惰性加载和缓存，适用于 Rust。

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/) [![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/) [![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE) [![crates.io](https://img.shields.io/crates/v/dataset-core.svg)](https://crates.io/crates/dataset-core)

[![CI](https://img.shields.io/github/actions/workflow/status/SomeB1oody/dataset-core/ci.yml?branch=master&label=CI)](https://github.com/SomeB1oody/dataset-core/actions/workflows/ci.yml)

## 概述

`dataset-core` 提供 `Dataset<T, E>`，用于保存目录路径和加载器。
加载器可以读取本地文件、下载远程文件、查询数据库或在内存中生成数据。
`T` 是加载结果的类型，`E` 是加载错误的类型。

`load` 使用 `OnceLock` 缓存首次成功加载的结果。
后续调用返回缓存值的引用。

## 安装

如只需数据集容器，请添加以下依赖。

```toml
[dependencies]
dataset-core = "0.6"
```

如需同时使用文件工具，请启用 `utils` 特性。

```toml
[dependencies]
dataset-core = { version = "0.6", features = ["utils"] }
```

## 特性

| 特性 | API | 额外依赖 |
|---|---|---|
| 无 | `Dataset<T, E>` | 无 |
| `utils` | 文件工具和错误类型 | `ureq`、`zip`、`flate2`、`tar`、`tempfile`、`sha2`、`thiserror` |

## 基本用法

```rust
use dataset_core::Dataset;

fn sample_loader(_dir: &str) -> Result<Vec<String>, std::io::Error> {
    // A file loader can read or download files from this directory.
    Ok(vec!["hello".to_string(), "world".to_string()])
}

fn main() {
    let ds = Dataset::new("./my_data", sample_loader);

    // The first successful load fills the cache.
    let data = ds.load().unwrap();
    assert_eq!(data.len(), 2);

    // Later calls return the same reference.
    let data_again = ds.load().unwrap();
    assert!(std::ptr::eq(data, data_again));
}
```

### `Dataset<T, E>` API

| 方法 | 返回类型 | 用途 |
|---|---|---|
| `new(dir, loader)` | `Dataset<T, E>` | 保存目录路径和加载器。 |
| `load()` | `Result<&T, E>` | 缓存为空时运行加载器。返回缓存值的引用。 |
| `load_mut()` | `Result<&mut T, E>` | 按需加载并返回缓存值的可变引用。 |
| `get()` | `Option<&T>` | 借用缓存值，无需调用加载器。 |
| `get_mut()` | `Option<&mut T>` | 借用缓存值以进行修改，无需调用加载器。 |
| `take()` | `Option<T>` | 移出缓存值，容器仍可复用。 |
| `into_inner()` | `Option<T>` | 消耗容器并移出缓存值。 |
| `set_loader(loader)` | `()` | 替换加载器并清空缓存。 |
| `invalidate()` | `()` | 清空缓存并保留当前加载器。 |
| `is_loaded()` | `bool` | 检查缓存中是否有值。 |
| `storage_dir()` | `&str` | 获取传给加载器的目录路径。 |

## 工具函数

启用 `utils` 特性后，可从 crate 根模块或 `utils` 模块使用这些函数。

| 函数 | 用途 |
|---|---|
| `download_to` | 将远程文件下载到指定目录。 |
| `download_to_with_retries` | 重试失败的下载请求，每次重试后将等待时间加倍。 |
| `unzip` | 解压 ZIP 归档。 |
| `gunzip` | 将首个 gzip 成员解压为输出文件。 |
| `untar` | 将 tar（`.tar`）归档解包到指定目录。 |
| `untar_gz` | 解压并解包 gzip 压缩的 tar（`.tar.gz` 或 `.tgz`）归档，无需写入中间 tar 文件。 |
| `sha256_file` | 计算文件的 SHA-256 散列值，用小写十六进制数字表示。 |
| `verify_sha256` | 将文件的 SHA-256 散列值与预期值比较。比较时忽略大小写。 |
| `read_latin1` | 以 Latin-1 编码读取文件。每个字节映射到数值相同的 Unicode 字符。 |
| `acquire_dataset` | 复用有效的缓存文件或准备新文件。若提供散列值，则校验新文件，再将新文件移至目标位置。 |

## 构建自定义数据集

将 `Dataset<T, E>` 封装在自定义类型中，为数据集提供自己的 API。
调用 `data` 时，此示例从存储目录下的 `labels.txt` 读取标签。

```rust
use dataset_core::Dataset;
use std::io;

type Records = (Vec<f64>, Vec<String>);

pub struct MyDataset {
    inner: Dataset<Records, io::Error>,
}

impl MyDataset {
    pub fn new(storage_dir: &str) -> Self {
        Self {
            inner: Dataset::new(storage_dir, |dir| {
                let labels = std::fs::read_to_string(
                    std::path::Path::new(dir).join("labels.txt"),
                )?;
                Ok((vec![1.0, 2.0], labels.lines().map(str::to_owned).collect()))
            }),
        }
    }

    pub fn data(&self) -> Result<&Records, io::Error> {
        self.inner.load()
    }
}
```

有关下载、CSV 解析、SHA-256 校验和多维数组的示例，请参阅 [`dataset-ml`](https://crates.io/crates/dataset-ml)。

## 性能

- `new` 保存目录路径和加载器，不执行 I/O。
- 缓存为空时，`load` 运行加载器。如果加载器返回错误，后续调用可以重试。
- 缓存中有值时，`load` 返回引用，不加锁、不分配内存，也不执行 I/O。
- 如果 `T` 实现 `Send + Sync`，就可以在线程间共享数据集。互斥锁保证同一时间只有 1 个线程运行加载器。

## 许可证

本项目采用 MIT 许可证。详情请参阅 [LICENSE](../../LICENSE)。

## 作者

**SomeB1oody** [stanyin64@gmail.com](mailto:stanyin64@gmail.com)
