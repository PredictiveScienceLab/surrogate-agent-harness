# Third-party notices

The code of this repository is under the MIT license in `LICENSE`. The files below are adapted from, or are a build
of, other projects. Each keeps the license of its source, reproduced here as published by that project.

Three files are **not** covered by anything in this document: `cases/burgers/workspace/simulator.py`,
`cases/kelvin-helmholtz/workspace/simulator.py` and `cases/kelvin-helmholtz/workspace/gen_testdata_chunked.py`.
They derive from the `data_gen_NLE` part of PDEBench, which NEC Laboratories Europe licenses for non-commercial
research only. Their terms are in the header of each file (see `cases/README.md`).

## Mechanical MNIST

Applies to `cases/mechanical-mnist/host/mm_solver.py`. Its mesh, elements, material model, weak form and load
schedule are adapted from `generate_dataset/Uniaxial_Extension_FEA_train_FEniCS.py` of
<https://github.com/elejeune11/Mechanical-MNIST> (fine solver) and `generate_dataset/run_FEA_simulation.py` of
<https://github.com/elejeune11/Mechanical-MNIST-Transfer-Learning> (coarse solver). The other files of that case
are written for this study.

`LICENSE` of Mechanical-MNIST:

```
MIT License

Copyright (c) 2019 elejeune11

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

`LICENSE` of Mechanical-MNIST-Transfer-Learning:

```
MIT License

Copyright (c) 2020 elejeune11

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

## PDEBench (MIT-licensed part)

Applies to:

- `cases/diffusion-reaction/workspace/simulator.py`, adapted from `pdebench/data_gen/src/sim_diff_react.py`;
- `cases/shallow-water/workspace/simulator.py`, a rewrite that follows the solver setup of
  `pdebench/data_gen/src/sim_radial_dam_break.py` and the sampling of `pdebench/data_gen/gen_radial_dam_break.py`.

Source: <https://github.com/pdebench/PDEBench>. `cases/darcy/workspace/simulator.py` is written from the PDEBench
paper's description and copies no PDEBench code.

`LICENSE.txt` of PDEBench:

```
Except where otherwise stated this code is released under the MIT license.

    Copyright 2022 NEC Labs Europe GmbH, Stuttgart University, CSIRO and PDEbench contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Clawpack

Applies to `harness/p7_env/wheels/clawpack-5.14.0-cp312-cp312-macosx_26_0_arm64.whl`, an unmodified build of
Clawpack 5.14.0 (<https://github.com/clawpack/clawpack>) from its source distribution; see the `README.md` beside
it. The wheel links the GNU Fortran runtime of the machine it is installed on and does not contain it.

`LICENSE` of Clawpack 5.14.0:

```
BSD 3-Clause License

Copyright (c) 1994-2018, Clawpack Developers
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
