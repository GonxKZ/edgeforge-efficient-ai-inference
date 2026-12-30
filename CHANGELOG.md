# Changelog

What changes for somebody who uses EdgeForge, by version. It follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/). While the version starts with 0, a contract between components can change in any of them.

## [Unreleased]

### Added

- `edgeforge compare` builds the variants of an experiment file, runs each one in its own process, reads from the engine what it really computed and says with an interval how much quality is lost. The exit code tells whether every variant is accepted (0), any is rejected (1), the proof is not enough (2) or nothing was judged (3).
- `edgeforge export` leaves a variant in a folder, with its scales, a manifest with the hash of every file and sixteen examples with their answers. `edgeforge infer` runs it on the examples of an `.npz`.
- `edgeforge doctor` lists the components that can run on this machine and what the others lack, and `edgeforge fetch` downloads the data of a family and checks every hash.
- Two families with made-up data, images and text with an attention cache, to go through the whole path without downloads or a graphics card.
- INT8 with static scales and pruning by magnitude. Whatever trains brings a control: the same training without the technique.
- Engines: ONNX Runtime on the processor, and PyTorch imitating the arithmetic of the file.
- The test split opens once. A record with the candidates, the engine, the margins and the number of examples is the only key.
- Margins for vision, time series and language, written before any of those networks is trained.
- A stopwatch in C++20 whose cost in instructions is tested.
- A container image that runs without network and without privileges.
