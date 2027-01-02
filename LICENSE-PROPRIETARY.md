# Proprietary additions

This repository is a modified version of NVIDIA cuVS
(https://github.com/NVIDIA/cuvs), based on upstream commit
99f8f00e66c7e1ee7bb4c92359a1c07bd9ecf562 (2026-11-24).

## What is licensed how

- **Upstream cuVS code** remains under the Apache License, Version 2.0 (see
  `LICENSE`). Nothing in this file changes the terms of the upstream code.
- **The additions and modifications made in this repository after that
  commit** are proprietary: Copyright (c) 2026 Chen Qin. All rights reserved.
  They are not licensed under the Apache License. They include the
  two-hop filtered CAGRA search (`filter_expansion_mode::PASSING_TWO_HOP` and
  `AUTO`, per-query bitsets, the bridge count, stepping stones, the per-traversal
  multi-CTA kernels) and the other changes listed in the history of this
  repository after the commit above.

You may not use, copy, modify, distribute, sublicense, decompile, disassemble
or otherwise reverse engineer the proprietary additions, in source or binary
form, except under a separate written agreement with the copyright holder.

## How files are marked

The copyright holder of the proprietary additions and modifications is Chen Qin.
The lines `Copyright (c) 2026. All rights reserved.` and
`Modifications Copyright (c) 2026. All rights reserved.` in the files of this
repository refer to this holder.

- A file added in this repository carries
  `SPDX-License-Identifier: LicenseRef-Proprietary` and a proprietary copyright
  line.
- An upstream file modified in this repository keeps its NVIDIA copyright line
  and adds a line for the modifications. Its identifier is
  `Apache-2.0 AND LicenseRef-Proprietary`: the upstream parts are Apache 2.0,
  and the modifications are proprietary.
- Upstream files that were not modified are unchanged and remain Apache 2.0.
- Files that cannot carry a comment (JSON tables), generated files (Rust bindings)
  and documentation pages are covered by this file: their changes after the commit
  above are proprietary in the same way.
