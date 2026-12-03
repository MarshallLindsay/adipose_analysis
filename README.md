# Adipose analysis

Analysis of adipose microscopy images (CZI). Source code lives in `src/`.

## Linux container

The Docker image runs headless analysis and model training. It builds the
ZEISS `pylibCZIrw` native extension from the same revision and submodules as
the Windows build. The Linux build uses GCC and CMake. Desktop Qt, Jupyter,
and test tools are outside the container's runtime dependencies.

```bash
docker build -t adipose-analysis .
mkdir -p runs
docker run --rm --shm-size=1g \
  --mount "type=bind,src=$PWD/data,dst=/app/data,readonly" \
  --mount "type=bind,src=$PWD/adipose_counting_results,dst=/app/adipose_counting_results,readonly" \
  --mount "type=bind,src=$PWD/runs,dst=/app/runs" \
  adipose-analysis
```

The default build uses CPU PyTorch. For GPU training, set the
`TORCH_INDEX_URL` build argument to a PyTorch CUDA wheel index compatible with
the host driver, then run with `--gpus all`. Mount a custom training YAML and
pass `python -m nn.train /path/to/config.yaml` after the image name to override
the default configuration. Slides, annotations, and run outputs are mounted at
runtime and stay outside the image.

## JupyterLab on Nautilus

From the project root, with `kubectl` configured for Nautilus, create the pod
and wait for JupyterLab to finish installing in the adipose `v1` image. If the
pod already exists, start with the `wait` command.

```bash
kubectl --context nautilus -n gpn-mizzou-muem create -f configs/jupyter-pod.yml
kubectl --context nautilus -n gpn-mizzou-muem wait \
  --for=condition=Ready pod/adipose-jupyter --timeout=5m
```

Start the port forward and leave it running in that terminal while you work.

```bash
kubectl --context nautilus -n gpn-mizzou-muem port-forward \
  --address 127.0.0.1 pod/adipose-jupyter 8888:8888
```

In a second terminal, retrieve the login token. Paste it into the
[local JupyterLab login page](http://127.0.0.1:8888/lab).

```bash
kubectl --context nautilus -n gpn-mizzou-muem exec adipose-jupyter -- cat /tmp/jupyter-token
```

Slides and counting results are mounted read-only at `/app/data` and
`/app/adipose_counting_results`. Save notebooks and outputs under `/app/runs`
to keep them after the pod's six-hour lifetime.

## Build for Windows

Build on Windows using PowerShell, from a native Windows checkout of this
project. Use **64-bit Python 3.14**; the build has been run with Python 3.14.8.
The commands below use the virtual environment's Python explicitly, so activation
is optional. Run commands one at a time and resolve any errors before continuing.

### 1. Install the build prerequisites

Install Git, Python 3.14, and Visual Studio Build Tools with the **Desktop
development with C++** workload (including the MSVC compiler and a Windows SDK).

Confirm which Python installations are available and check the selected interpreter:

```powershell
py -0p
py -3.14 -c "import sys, struct; print(sys.executable); print(sys.version); assert struct.calcsize('P') * 8 == 64, '64-bit Python required'"
```

Install vcpkg once per machine. If it is already installed, use its existing
directory instead of cloning it again:

```powershell
git clone https://github.com/microsoft/vcpkg.git "$env:USERPROFILE\vcpkg"
& "$env:USERPROFILE\vcpkg\bootstrap-vcpkg.bat"
```

Set the root in each PowerShell session used for building:

```powershell
$env:VCPKG_INSTALLATION_ROOT = "$env:USERPROFILE\vcpkg"
& "$env:VCPKG_INSTALLATION_ROOT\vcpkg.exe" version
```

### 2. Prepare the Python environment

From the root of the Windows project checkout:

```powershell
py -3.14 -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install --upgrade pip setuptools wheel packaging
.\.venv-win\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv-win\Scripts\python.exe -m pip install cmake
```

Put the native CMake executable on PATH in this session. The executable in
`.venv-win\Scripts` is a Python launcher that can fail inside an isolated build:

```powershell
$cmakeBin = & .\.venv-win\Scripts\python.exe -c "import cmake; print(cmake.CMAKE_BIN_DIR)"
$env:PATH = "$cmakeBin;$env:PATH"
Get-Command cmake | Select-Object Source
cmake --version
```

The reported executable should end with `cmake\data\bin\cmake.exe`. Repeat the
PATH setup if you open a new PowerShell session.

### 3. Build and install the CZI reader

Build `pylibCZIrw` from source into this same environment. Use a native Windows
directory, rather than a WSL network path. The project's packaging instructions
use ZEISS/pylibczirw revision `da1d0e5`, including its submodules.

Choose a clone location (change this example if needed), then clone and initialize it:

```powershell
$cziSource = "$env:USERPROFILE\Documents\GitHub\pylibczirw"
git clone https://github.com/ZEISS/pylibczirw.git "$cziSource"
git -C "$cziSource" checkout da1d0e5
git -C "$cziSource" submodule update --init --recursive
```

If you already have the checkout used for a successful build, set `$cziSource`
to that directory and skip cloning. Install with build isolation disabled so the
build can use the tools installed in `.venv-win`:

```powershell
.\.venv-win\Scripts\python.exe -m pip install --no-build-isolation "$cziSource"
.\.venv-win\Scripts\python.exe -c "from pylibCZIrw import czi; print('CZI import OK')"
.\.venv-win\Scripts\python.exe -m pip check
```

The source build uses vcpkg to install `curl[ssl]` and `eigen3` for
`x64-windows-static`; the first build can take a while. The CZI import check
must pass before packaging.

### 4. Package and check the application

Confirm the spec is present, then run PyInstaller from the project root:

```powershell
Test-Path .\packaging\adipose.spec
.\.venv-win\Scripts\python.exe -m PyInstaller packaging\adipose.spec
```

The executable is `dist\AdiposeAnalysis\AdiposeAnalysis.exe`. Distribute the
**entire `dist\AdiposeAnalysis` folder**, including its supporting files.

Launch the executable, select a folder of CZI images, open a slide, navigate
between slides, and place a click. Confirm that metadata and click files are
written to the selected results folder. Repeat this check on the target Windows PC.

### Troubleshooting

- **CMake missing or `No module named 'cmake'`:** repeat the native CMake PATH
  setup in step 2 and keep `--no-build-isolation` on the CZI install command.
- **`vcpkg installation not found`:** set `VCPKG_INSTALLATION_ROOT` in the same
  PowerShell session to the directory containing `vcpkg.exe`.
- **Compiler or Windows SDK missing:** use Visual Studio Installer to install
  the Desktop development with C++ workload.
- **`Spec file "packaging\adipose.spec" not found`:** confirm you are in the
  project root. The current `.gitignore` excludes `*.spec`, so a fresh clone may
  be missing this file. Copy the existing spec from the WSL workspace:

  ```powershell
  New-Item -ItemType Directory -Force .\packaging | Out-Null
  wsl.exe --exec cat /home/marshall/mayo/adipose_analysis/packaging/adipose.spec |
      Set-Content -Encoding utf8 .\packaging\adipose.spec
  ```

  This command assumes the default WSL distribution contains that workspace;
  adjust the distribution or path for your machine. To include the spec in
  future Git clones, add `!packaging/adipose.spec` after `*.spec` in `.gitignore`
  and commit the spec file.

## Tests

Tests use pytest. Configuration is in `pyproject.toml`: the suite is `tests/`, and `src/` is on the import path so tests can `import utils` and `import main`.

### Run the tests

From the project root:

```bash
python -m pytest
```

Pytest collects every `test_*` function in files named `test_*.py` or `*_test.py` under `tests/`.

### Add a test

Create a new file under `tests/` when the tests cover a different part of the project, for example `tests/test_utils.py`. Each test is its own function:

```python
def test_get_file_paths_returns_matching_files(tmp_path):
    ...
```

Shared setup belongs in `tests/conftest.py` as fixtures.

A few conventions that keep the suite easy to run:

1. Name files `test_*.py` and functions `test_*`. Pytest only collects those names.
2. Give each test one behavior, and keep tests independent of each other.
3. Put repeated setup in a fixture in `tests/conftest.py` instead of copying it into each test.
