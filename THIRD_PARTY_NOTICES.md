# Third-party notices

This repository contains no third-party code or weights, except the files in
[localization/memor_port](localization/memor_port/), which are derived from the projects named below. Everything else is
downloaded or installed on your computer from its original source, under its own terms.

| Project | How it is used | Code licence | Weight licence | Link |
| --- | --- | --- | --- | --- |
| Memor | Builds the 3D room map. `localization/memor_port` is derived from its code. | FAIR Noncommercial Research License | FAIR Noncommercial Research License, access on request | [code](https://github.com/facebookresearch/memor), [weights](https://huggingface.co/facebook/memor) |
| MoGe | Depth from one picture (MoGe-2, ViT-B). The convolution head in `memor_mlx.py` follows it, through Memor. | MIT, its DINOv2 parts Apache 2.0 | CC BY-NC-SA 4.0 | [code](https://github.com/microsoft/MoGe), [weights](https://huggingface.co/microsoft/moge-2-vitb-normal) |
| utils3d-moge | Helper functions that MoGe needs. The edge masks in `memor_mlx_session.py` follow utils3d, through Memor. | MIT for utils3d. The downloaded folder has no licence file of its own. | none | [code](https://github.com/EasternJournalist/utils3d-moge) |
| XFeat | Finds matching points to locate the drone in the map | Apache 2.0 | Apache 2.0, part of the code repository | [code](https://github.com/verlab/accelerated_features) |
| DINOv3 | Not downloaded separately. It is the image encoder inside Memor, and `memor_mlx.py` follows it, through Memor. | DINOv3 License | DINOv3 License | [code](https://github.com/facebookresearch/dinov3), [licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license) |
| MLX | Runs the live map on Apple Silicon | MIT | none | [code](https://github.com/ml-explore/mlx) |
| ROS 2 Jazzy | Connects the programs, shows the map in RViz | Apache 2.0 or BSD, depending on the package | none | [documentation](https://docs.ros.org/en/jazzy/) |

The other Python packages are listed in [requirements.txt](requirements.txt). They are installed, not included.

## Notices for localization/memor_port

**Memor.** All six Python files in the folder are derived from Memor, Copyright (c) Meta Platforms, Inc. and affiliates and
Carnegie Mellon University. They are modified; the head of each file says how. They are distributed under the FAIR
Noncommercial Research License. The full text, with the acceptable use policy, is in
[localization/memor_port/LICENSE](localization/memor_port/LICENSE).

The licence also covers the weights, converted weights, and outputs such as room maps. All of these are for noncommercial
research only.

**DINOv3.** The encoder in `memor_mlx.py` follows DINOv3 by Meta Platforms, through Memor. Built with DINOv3. The DINOv3 License
is in [localization/memor_port/LICENSE-DINOv3](localization/memor_port/LICENSE-DINOv3).

**MoGe.** Parts of `memor_mlx.py`: Copyright (c) Microsoft Corporation, MIT License.

**utils3d.** Parts of `memor_mlx_session.py`: Copyright (c) 2022 EasternJournalist, MIT License.

The MIT License for these two parts:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
> files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
> modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
> ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
