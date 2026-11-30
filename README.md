[简体中文](https://github.com/SomeB1oody/dataset-core/blob/master/README.zh-CN.md) | English

# dataset-core workspace

Use this Cargo workspace to build and use Rust dataset loaders. It contains 2 crates.

[![rustc](https://img.shields.io/badge/rustc-1.88%2B-brown)](https://www.rust-lang.org/) [![edition](https://img.shields.io/badge/edition-2024-orange)](https://doc.rust-lang.org/edition-guide/) [![License](https://img.shields.io/badge/License-MIT-green)](https://github.com/SomeB1oody/dataset-core/blob/master/LICENSE)

[![CI](https://img.shields.io/github/actions/workflow/status/SomeB1oody/dataset-core/ci.yml?branch=master&label=CI)](https://github.com/SomeB1oody/dataset-core/actions/workflows/ci.yml)

## Crates

| Crate | What it provides |
|---|---|
| [`dataset-core`](crates/dataset-core) | The thread-safe `Dataset<T, E>` type loads data on demand and caches it. The optional `utils` feature adds downloads, ZIP, TAR, and TAR.GZ extraction, GZIP decompression, and SHA-256 checks. |
| [`dataset-ml`](crates/dataset-ml) | Built-in loaders for datasets such as Iris, Adult, Titanic, Covtype, Abalone, SMS Spam, and 20 Newsgroups. The loaders use `dataset-core`. |

## Dependencies

To load and cache your own data, add `dataset-core`.

```toml
[dependencies]
dataset-core = "0.6"
```

To also use the download, archive, and hash functions, enable `utils`.

```toml
[dependencies]
dataset-core = { version = "0.6", features = ["utils"] }
```

For built-in loaders and preprocessing functions, add `dataset-ml`. It includes `dataset-core` as a dependency.

```toml
[dependencies]
dataset-ml = "0.5"
```

To enable only the built-in loaders, turn off the default features and enable `dataset`.

```toml
[dependencies]
dataset-ml = { version = "0.5", default-features = false, features = ["dataset"] }
```

## Development

This workspace uses Rust edition 2024. The minimum supported Rust version is 1.88.0. Many dataset loader tests download files over the network.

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

## Changelogs

- [`crates/dataset-core/CHANGELOG.md`](crates/dataset-core/CHANGELOG.md)
- [`crates/dataset-ml/CHANGELOG.md`](crates/dataset-ml/CHANGELOG.md)

## License

This project uses the MIT License. See [LICENSE](LICENSE) for details.

## Code of Conduct

Review the [Code of Conduct](CODE_OF_CONDUCT.md) before contributing.

## Contributing

Contributions are welcome. Open an issue or a pull request on [SomeB1oody/dataset-core](https://github.com/SomeB1oody/dataset-core).

## Author

**SomeB1oody** ([stanyin64@gmail.com](mailto:stanyin64@gmail.com))
