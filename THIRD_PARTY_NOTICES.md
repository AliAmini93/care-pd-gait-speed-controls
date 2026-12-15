# Third-party notices

The repository's own code is under the MIT License in [LICENSE](LICENSE). This file covers code that was copied or
derived from other projects, and names third-party material that is deliberately **not** included.

## Vendored MoMask encoder modules

These four files are inference-only copies of modules from the CARE-PD benchmark repository:

| File here | Source file in TaatiTeam/CARE-PD |
|---|---|
| `scripts/care_pd/vendor_momask_encdec.py` | `model/momask/encdec.py` |
| `scripts/care_pd/vendor_momask_quantizer.py` | `model/momask/quantizer.py` |
| `scripts/care_pd/vendor_momask_residual_vq.py` | `model/momask/residual_vq.py` |
| `scripts/care_pd/vendor_momask_resnet.py` | `model/momask/resnet.py` |

- **Source:** <https://github.com/TaatiTeam/CARE-PD> at commit `9bc22b0258b15369cd8b62f2de20c70b3754349f`, under the
  MIT License, Copyright (c) 2025 TaatiTeam.
- **Upstream origin:** the CARE-PD files derive from MoMask, <https://github.com/EricGuo5513/momask-codes>
  (commit `94a6636c9c463b7a9414c3401a6f1b67e6c51824`), under the MIT License, Copyright (c) 2023 Chuan Guo.
- **Quantizer:** `vendor_momask_quantizer.py` also borrows from vector-quantize-pytorch,
  <https://github.com/lucidrains/vector-quantize-pytorch>, under the MIT License, Copyright (c) 2020 Phil Wang.
- **Changes:** the header comment of each file states what changed. Intra-package import lines were rewritten to the
  flat `vendor_momask_*` module names. In the quantizer, one functional line differs: `reset_codebook` no longer forces
  `.cuda()` on the zero-initialised codebook buffer. `scripts/care_pd/momask_encoder.py` is not a copy. It assembles
  these modules with the option values of the official model configuration.

The full permission text for each copyright holder follows.

### TaatiTeam/CARE-PD

```
MIT License

Copyright (c) 2025 TaatiTeam

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### EricGuo5513/momask-codes

```
MIT License

Copyright (c) 2023 Chuan Guo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### lucidrains/vector-quantize-pytorch

```
MIT License

Copyright (c) 2020 Phil Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Code derived from MotionBERT (Apache License 2.0)

| File here | What is derived |
|---|---|
| `scripts/care_pd/sequence_motionbert.py` | DSTformer backbone and action head |
| `scripts/care_pd/tuning_train.py` | class `PooledHead` only (layout of the action head) |
| `scripts/care_pd/sequence_kinematics.py` | `crop_scale_fixed()` only |

- **Source:** <https://github.com/Walter0807/MotionBERT> at commit `705d3a9`, files `lib/model/DSTformer.py`,
  `lib/model/model_action.py` and `lib/utils/utils_data.py`.
- **Licence:** Apache License 2.0. [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) is an unchanged copy of the licence
  file of that repository, whose appendix names "Active3DPose Authors" as copyright holder. These parts stay under the
  Apache License 2.0, not under this repository's MIT License.
- **Changes:** rewritten as one file; key-padding masks in temporal attention; masked temporal mean in the head; 64-frame
  windows; three output classes; hash-checked, weights-only checkpoint loading; a fixed crop ratio.
- `DropPath` in `scripts/care_pd/sequence_layers.py` is the usual short formulation of stochastic depth, as also found in
  pytorch-image-models (Copyright 2020 Ross Wightman, Apache License 2.0).

## Third-party code that is not included

| Component | Reason |
|---|---|
| CTR-GCN, <https://github.com/Uason-Chen/CTR-GCN> | Licence is CC BY-NC 4.0, which this MIT repository cannot grant |
| SkateFormer, <https://github.com/KAIST-VICLab/SkateFormer> | An MIT licence file and a README restriction to research and education conflict |
| MultiROCKET transform, <https://github.com/ChangWeiTan/MultiRocket> | The authors' code is under the GNU GPL version 3. The original analysis used a separate implementation, written after that code had been read. Its compatibility with the MIT licence of this repository is not established, so it is left out too |

The methods are described in MiniRocket (Dempster et al., KDD 2021) and MultiRocket (Tan et al., Data Mining and
Knowledge Discovery, 2022). `scripts/care_pd/sequence_multirocket.py` holds only our own code around the transform: the
average over the windows of a walk, the ridge classifier and the softmax of its scores.

The commands accept a file that you supply for each of these components (`--network-module`). See
[docs/sequence_protocol.md](docs/sequence_protocol.md). You are responsible for the licence of that file. Nothing in this
table is a legal opinion. `run_full_population.py b2` takes the same MultiROCKET file as your sequence and tuning runs
(`--network-module M08=FILE`). The full-population extension adds no third-party code.

## What is not distributed

No checkpoint, normalization file, dataset file or derived array is distributed here. The `fetch-encoder-inputs`
command downloads the pinned MoMask checkpoint and the 16 HumanML3D normalization files from the CARE-PD repository
at the commit above, and the HumanML3D-format inputs from the CARE-PD Dataverse record. It does so only when you pass
`--accept-care-pd-terms`, and the files stay in your own data folder. Those files are covered by their own terms, not
by this repository's licence.

The SMPL body model, the 17-joint Human3.6M regressor and the MotionBERT checkpoint are likewise not distributed and are
never downloaded. The sequence commands read your own copies, check a pinned SHA-256, and only after you pass
`--accept-third-party-terms`. SMPL is licensed for non-commercial research by its owner. The authors of
MotionBERT publish the checkpoint with the same Apache-2.0 licence file; that file does not address the terms of the motion
datasets that the checkpoint was trained on. The original author and the terms of the regressor file are not stated where
it is published. Whether you may use these files is your decision.
