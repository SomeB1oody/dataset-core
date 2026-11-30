简体中文 | [English](https://github.com/SomeB1oody/dataset-core/blob/master/README.md)

# dataset-core 工作区

此 Cargo 工作区用于构建和使用 Rust 数据集加载器。工作区包含 2 个 crate。

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/) [![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/) [![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE)

[![CI](https://img.shields.io/github/actions/workflow/status/SomeB1oody/dataset-core/ci.yml?branch=master&label=CI)](https://github.com/SomeB1oody/dataset-core/actions/workflows/ci.yml)

## 包含的 crate

| Crate | 提供的内容 |
|---|---|
| [`dataset-core`](crates/dataset-core) | 线程安全的 `Dataset<T, E>` 类型按需加载并缓存数据。可选的 `utils` 功能提供下载、ZIP、TAR 和 TAR.GZ 解包、GZIP 解压和 SHA-256 校验。 |
| [`dataset-ml`](crates/dataset-ml) | 内置加载器支持 Iris、Adult、Titanic、Covtype、Abalone、SMS Spam 和 20 Newsgroups 等数据集。加载器使用 `dataset-core`。 |

## 依赖

如需加载并缓存自己的数据，请添加 `dataset-core`。

```toml
[dependencies]
dataset-core = "0.6"
```

如果还需要下载、归档处理和哈希函数，请启用 `utils`。

```toml
[dependencies]
dataset-core = { version = "0.6", features = ["utils"] }
```

如需内置加载器和预处理函数，请添加 `dataset-ml`。它依赖 `dataset-core`。

```toml
[dependencies]
dataset-ml = "0.5"
```

如需仅启用内置加载器，请关闭默认功能并启用 `dataset`。

```toml
[dependencies]
dataset-ml = { version = "0.5", default-features = false, features = ["dataset"] }
```

## 开发

此工作区使用 Rust 2024 版次。支持的最低 Rust 版本是 1.88.0。许多数据集加载器测试会通过网络下载文件。

```bash
# Build the workspace
cargo build --workspace --all-features

# Check each crate
cargo check -p dataset-core
cargo check -p dataset-core --features utils
cargo check -p dataset-ml

# Run tests
cargo test -p dataset-core --features utils
cargo test -p dataset-ml
cargo test --workspace --all-features

# Build and open the documentation
cargo doc --workspace --all-features --no-deps --open

# Check and format the code
cargo clippy --workspace --all-features --all-targets -- -D warnings
cargo fmt --all
```

## 变更日志

- [`crates/dataset-core/CHANGELOG.md`](crates/dataset-core/CHANGELOG.md)
- [`crates/dataset-ml/CHANGELOG.md`](crates/dataset-ml/CHANGELOG.md)

## 许可证

此项目采用 MIT 许可证。详见 [LICENSE](LICENSE)。

## 行为准则

参与贡献前，请阅读[行为准则](CODE_OF_CONDUCT.md)。

## 贡献

欢迎贡献。请在 [SomeB1oody/dataset-core](https://github.com/SomeB1oody/dataset-core) 提交 issue 或 pull request。

## 作者

**SomeB1oody**（[stanyin64@gmail.com](mailto:stanyin64@gmail.com)）
