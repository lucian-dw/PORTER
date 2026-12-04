"""Build the native PORTER library for the active Linux or Windows PyTorch + CUDA environment.

Requires a CUDA toolkit (providing nvcc), a C++17/C++20 compiler (g++ on Linux
or MSVC cl.exe on Windows), and a CUDA-enabled PyTorch installation. Does not
install packages or link libpython. Supports auto-detecting the active GPU
architecture (--arch auto) or explicit cross-compilation (--arch sm_80/sm_90/...).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ("frontal", "layout", "leaf", "dense_inverse", "runtime")


def read_version_metadata() -> dict[str, object]:
    """Read version/ABI metadata from python/porter/_version.py via AST (no imports)."""
    tree = ast.parse((ROOT / "python/porter/_version.py").read_text(encoding="utf-8"))
    ns: dict[str, object] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            ns[node.targets[0].id] = ast.literal_eval(node.value)
    return {
        "version": str(ns["__version__"]),
        "abi": int(ns["ABI_VERSION"]),
        "symbolic_schema": int(ns["SYMBOLIC_SCHEMA"]),
    }


def existing_library(name: str, directories: list[Path]) -> Path:
    """Resolve toolkit symlinks and versioned wheel shared libraries in priority order."""
    for directory in directories:
        exact = directory / f"lib{name}.so"
        if exact.is_file():
            return exact.resolve()
        candidates = sorted(directory.glob(f"lib{name}.so.*"))
        if candidates:
            return candidates[0].resolve()
    raise RuntimeError(f"lib{name}.so was not found in: {', '.join(map(str, directories))}")


def existing_win_lib(name: str, directories: list[Path]) -> Path:
    for directory in directories:
        exact = directory / f"{name}.lib"
        if exact.is_file():
            return exact.resolve()
    raise RuntimeError(f"{name}.lib was not found in: {', '.join(map(str, directories))}")


def source_stat(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def resolve_arch(requested: str, torch_mod) -> str:
    if requested != "auto":
        if not re.fullmatch(r"sm_\d{2,3}", requested):
            raise RuntimeError(
                f"Invalid --arch {requested!r}; expected 'auto' or 'sm_XX' (e.g., sm_80, sm_90)"
            )
        if int(requested[3:]) < 70:
            raise RuntimeError(f"PORTER requires compute capability >= sm_70 (got {requested})")
        return requested
    if not torch_mod.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected for --arch auto; pass an explicit target such as --arch sm_80"
        )
    major, minor = torch_mod.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    if major * 10 + minor < 70:
        raise RuntimeError(f"PORTER requires compute capability >= sm_70 (detected {arch})")
    return arch


def cuda_target_subdir() -> str:
    machine = platform.machine().lower()
    return "sbsa-linux" if machine in ("aarch64", "arm64") else "x86_64-linux"


def _format_cmd(cmd: list[str]) -> str:
    return subprocess.list2cmdline(cmd) if sys.platform == "win32" else shlex.join(cmd)


def _detect_cxx_std(torch_root: Path) -> str:
    aten_h = torch_root / "include/ATen/ATen.h"
    if aten_h.is_file() and "C++20" in aten_h.read_text(encoding="utf-8", errors="ignore"):
        return "c++20"
    return "c++17"


def _collect_deps() -> list[Path]:
    deps = sorted(p for p in (ROOT / "src").rglob("*") if p.suffix in (".h", ".inc"))
    return [*deps, ROOT / "include/porter.h", ROOT / "python/porter/_version.py", Path(__file__)]


def _discover_msvc_env() -> dict[str, str]:
    """Return an environment dict with MSVC x64 cl.exe/link.exe/INCLUDE/LIB configured."""
    env = os.environ.copy()
    if shutil.which("cl.exe", path=env.get("PATH")) and env.get("INCLUDE") and env.get("LIB"):
        return env

    vcvars_candidates: list[Path] = []
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        out = subprocess.check_output(
            [
                str(vswhere),
                "-all",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            text=True,
        )
        for line in out.splitlines():
            p = Path(line.strip()) / r"VC\Auxiliary\Build\vcvars64.bat"
            if p.is_file():
                vcvars_candidates.append(p)
    for base in (
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    ):
        if base.is_dir():
            for p in sorted(base.glob(r"*\*\VC\Auxiliary\Build\vcvars64.bat"), reverse=True):
                if p not in vcvars_candidates:
                    vcvars_candidates.append(p)

    if not vcvars_candidates:
        raise RuntimeError(
            "MSVC x64 toolchain (cl.exe / vcvars64.bat) not found. "
            "Run from a Visual Studio x64 Native Tools prompt or install VS C++ Build Tools."
        )
    dump = subprocess.check_output(
        f'call "{vcvars_candidates[0]}" >nul && set', shell=True, text=True
    )
    resolved = env.copy()
    for line in dump.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            resolved[k] = v
    return resolved


def _plan_windows(
    out: Path, torch, arch: str, cuda: Path, meta: dict[str, object]
) -> dict[str, object]:
    build_env = _discover_msvc_env()
    nvcc = cuda / "bin/nvcc.exe"
    if not nvcc.is_file():
        raise RuntimeError(f"nvcc.exe does not exist: {nvcc}")
    cl_exe = shutil.which("cl.exe", path=build_env.get("PATH"))
    link_exe = shutil.which("link.exe", path=build_env.get("PATH"))
    if not cl_exe or not link_exe:
        raise RuntimeError("MSVC cl.exe or link.exe was not found after vcvars64 initialization")

    tr = Path(torch.__file__).resolve().parent
    cuda_lib_dirs = [p for p in (cuda / "lib/x64", cuda / "lib") if p.is_dir()]
    cublas = existing_win_lib("cublas", cuda_lib_dirs)
    cudart = existing_win_lib("cudart", cuda_lib_dirs)
    torch_libs = [
        existing_win_lib(name, [tr / "lib"])
        for name in ("torch_cpu", "torch_cuda", "c10", "c10_cuda")
    ]
    cuda_includes = [p for p in (cuda / "include",) if p.is_dir()]
    includes = [
        tr / "include",
        tr / "include/torch/csrc/api/include",
        *cuda_includes,
        ROOT / "include",
        ROOT / "src",
    ]
    nvcc_includes = [*cuda_includes, ROOT / "include"]
    cxx_std = _detect_cxx_std(tr)
    sm_num = arch[3:]
    cl_ver = subprocess.run([cl_exe], capture_output=True, text=True, env=build_env).stderr
    env_info = dict(
        platform="windows",
        porter_version=meta["version"],
        porter_abi=meta["abi"],
        symbolic_schema=meta["symbolic_schema"],
        python=sys.executable,
        torch_version=torch.__version__,
        torch_cuda=torch.version.cuda,
        cxx_std=cxx_std,
        compiler=cl_ver.splitlines()[0].strip(),
        nvcc=subprocess.check_output([str(nvcc), "--version"], text=True, env=build_env).strip(),
        arch=arch,
        ptx=f"compute_{sm_num}",
        cublas=str(cublas),
        cudart=str(cudart),
    )

    compile_specs: list[tuple[Path, Path, list[str]]] = []
    for name in SOURCES:
        src = ROOT / f"src/{name}.{'cpp' if name == 'runtime' else 'cu'}"
        obj = out / f"{name}.obj"
        if name == "runtime":
            cmd = [
                cl_exe, "/nologo", "/O2", "/MD", "/EHsc", "/bigobj", "/utf-8", "/Zc:__cplusplus",
                f"/std:{cxx_std}", "/DPORTER_BUILD_DLL", "/DNOMINMAX",
                "/wd4251", "/wd4275", "/wd4244", "/wd4267",
                *[f"/I{p}" for p in includes], "/c", str(src), f"/Fo{obj}",
            ]
        else:
            cmd = [
                str(nvcc), "-O3", "-std=c++17", "-ccbin", str(Path(cl_exe).parent),
                "-Xcompiler", "/MD,/EHsc,/wd4244,/wd4267",
                *[f"-I{p}" for p in nvcc_includes],
                f"-gencode=arch=compute_{sm_num},code=[{arch},compute_{sm_num}]",
                "-c", str(src), "-o", str(obj),
            ]
        compile_specs.append((src, obj, cmd))

    dll_path, imp_lib = out / "porter.dll", out / "porter.lib"
    link = [
        link_exe, "/nologo", "/DLL", f"/OUT:{dll_path}", f"/IMPLIB:{imp_lib}",
        *[str(out / f"{x}.obj") for x in ("runtime", "frontal", "layout", "leaf", "dense_inverse")],
        *[str(p) for p in torch_libs], str(cublas), str(cudart),
    ]
    smoke = [
        cl_exe, "/nologo", "/O2", "/MD", "/EHsc", "/std:c++17",
        f"/I{ROOT / 'include'}", *[f"/I{p}" for p in cuda_includes],
        str(ROOT / "examples/01_native_c_abi.cpp"),
        f"/Fo{out / 'porter_smoke.obj'}", f"/Fe{out / 'porter_smoke.exe'}",
        "/link", str(imp_lib), str(cudart),
    ]
    return dict(
        env_info=env_info,
        compile_specs=compile_specs,
        link=link,
        smoke=smoke,
        lib_path=dll_path,
        pkg_lib_name="porter.dll",
        manifest_extra=dict(platform="windows"),
        subprocess_env=build_env,
    )


def _plan_linux(
    args, out: Path, torch, arch: str, cuda: Path, meta: dict[str, object]
) -> dict[str, object]:
    nvcc = cuda / "bin/nvcc"
    cxx_tokens = shlex.split(args.cxx)
    if not cxx_tokens:
        raise RuntimeError("Empty --cxx compiler specification")
    cxx_exe = shutil.which(cxx_tokens[0])
    if not nvcc.is_file():
        raise RuntimeError(f"nvcc does not exist: {nvcc}")
    if cxx_exe is None:
        raise RuntimeError(f"C++ compiler is not available: {args.cxx}")
    cxx_cmd = [cxx_exe, *cxx_tokens[1:]]
    # For compiler wrappers like `ccache g++`, pass the underlying compiler to nvcc -ccbin.
    nvcc_ccbin = shutil.which(cxx_tokens[-1]) or cxx_exe

    target_dir = cuda_target_subdir()
    tr = Path(torch.__file__).resolve().parent
    site = tr.parent
    libdirs = list(
        dict.fromkeys(
            p
            for p in (
                tr / "lib",
                site / "nvidia/cublas/lib",
                site / "nvidia/cuda_runtime/lib",
                cuda / "lib64",
                cuda / f"targets/{target_dir}/lib",
            )
            if p.is_dir()
        )
    )
    cublas = existing_library("cublas", libdirs)
    cudart = existing_library("cudart", libdirs)
    for name in ("torch_cpu", "torch_cuda", "c10", "c10_cuda"):
        existing_library(name, [tr / "lib"])

    cuda_includes = [
        p for p in (cuda / "include", cuda / f"targets/{target_dir}/include") if p.is_dir()
    ]
    includes = [
        tr / "include",
        tr / "include/torch/csrc/api/include",
        *cuda_includes,
        ROOT / "include",
        ROOT / "src",
    ]
    nvcc_includes = [*cuda_includes, ROOT / "include"]
    cxx_std = _detect_cxx_std(tr)
    cxx_abi = int(torch.compiled_with_cxx11_abi())
    sm_num = arch[3:]
    env_info = dict(
        platform="linux",
        porter_version=meta["version"],
        porter_abi=meta["abi"],
        symbolic_schema=meta["symbolic_schema"],
        python=sys.executable,
        torch_version=torch.__version__,
        torch_cuda=torch.version.cuda,
        cxx_abi=cxx_abi,
        cxx_std=cxx_std,
        compiler=subprocess.check_output([nvcc_ccbin, "--version"], text=True).splitlines()[0],
        nvcc=subprocess.check_output([str(nvcc), "--version"], text=True).strip(),
        arch=arch,
        ptx=f"compute_{sm_num}",
        cublas=str(cublas),
        cudart=str(cudart),
    )

    compile_specs: list[tuple[Path, Path, list[str]]] = []
    for name in SOURCES:
        src = ROOT / f"src/{name}.{'cpp' if name == 'runtime' else 'cu'}"
        obj = out / f"{name}.o"
        if name == "runtime":
            cmd = [
                *cxx_cmd, "-O2", f"-std={cxx_std}", "-fPIC",
                f"-D_GLIBCXX_USE_CXX11_ABI={cxx_abi}",
                *[f"-I{p}" for p in includes], "-c", str(src), "-o", str(obj),
            ]
        else:
            cmd = [
                str(nvcc), "-O3", "-std=c++17", "-ccbin", nvcc_ccbin, "-Xcompiler", "-fPIC",
                f"-D_GLIBCXX_USE_CXX11_ABI={cxx_abi}", *[f"-I{p}" for p in nvcc_includes],
                f"-gencode=arch=compute_{sm_num},code=[{arch},compute_{sm_num}]",
                "-c", str(src), "-o", str(obj),
            ]
        compile_specs.append((src, obj, cmd))

    # Use DT_RPATH (--disable-new-dtags) so transitive Torch/CUDA shared
    # libraries resolve reliably without requiring LD_LIBRARY_PATH.
    rpath_flags = [
        "-Wl,--disable-new-dtags",
        *[f"-L{p}" for p in libdirs],
        *[f"-Wl,-rpath,{p}" for p in libdirs],
    ]
    lib_path = out / "libporter.so"
    link = [
        *cxx_cmd, "-shared",
        *[str(out / f"{x}.o") for x in ("runtime", "frontal", "layout", "leaf", "dense_inverse")],
        *rpath_flags, "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda",
        str(cublas), str(cudart), "-o", str(lib_path),
    ]
    # Link porter_smoke strictly against libporter + cudart to verify DT_RPATH closure
    # and pure C ABI isolation (no LibTorch symbols on the client link line).
    smoke = [
        *cxx_cmd, "-O2", "-std=c++17", f"-I{ROOT / 'include'}", *[f"-I{p}" for p in cuda_includes],
        str(ROOT / "examples/01_native_c_abi.cpp"), "-Wl,--disable-new-dtags",
        f"-L{out}", f"-Wl,-rpath,{out}", f"-Wl,-rpath,{cudart.parent}",
        "-lporter", str(cudart), "-o", str(out / "porter_smoke"),
    ]
    return dict(
        env_info=env_info,
        compile_specs=compile_specs,
        link=link,
        smoke=smoke,
        lib_path=lib_path,
        pkg_lib_name="libporter.so",
        manifest_extra=dict(platform="linux", cxx_abi=cxx_abi),
        subprocess_env=None,
    )


def _execute_build(args, out: Path, plan: dict[str, object], torch, arch: str, meta: dict) -> None:
    deps = _collect_deps()
    env_info = plan["env_info"]
    sub_env = plan["subprocess_env"]
    commands = [
        dict(
            command=cmd,
            object=obj,
            fingerprint=json.dumps(
                dict(
                    environment=env_info,
                    command=cmd,
                    source_stats={str(p.relative_to(ROOT)): source_stat(p) for p in [src, *deps]},
                ),
                sort_keys=True,
            ),
        )
        for src, obj, cmd in plan["compile_specs"]
    ]

    if args.dry_run:
        print(json.dumps(env_info, indent=2))
        for item in commands:
            print(_format_cmd(item["command"]))
        print(_format_cmd(plan["link"]))
        if not args.no_smoke:
            print(_format_cmd(plan["smoke"]))
        return

    out.mkdir(parents=True, exist_ok=True)
    for item in commands:
        stamp = item["object"].with_suffix(".fingerprint")
        fresh = (
            not args.clean
            and item["object"].is_file()
            and stamp.is_file()
            and stamp.read_text(encoding="utf-8") == item["fingerprint"]
        )
        if fresh:
            print(f"up to date: {item['object'].name}", flush=True)
            continue
        stamp.unlink(missing_ok=True)
        print(_format_cmd(item["command"]), flush=True)
        subprocess.run(item["command"], check=True, env=sub_env)
        stamp.write_text(item["fingerprint"], encoding="utf-8")

    subprocess.run(plan["link"], check=True, env=sub_env)
    if not args.no_smoke:
        subprocess.run(plan["smoke"], check=True, env=sub_env)
    lib_path: Path = plan["lib_path"]
    if args.install_lib:
        pkg_lib = ROOT / "python/porter" / str(plan["pkg_lib_name"])
        shutil.copy2(lib_path, pkg_lib)
        print(f"copied {pkg_lib}", flush=True)

    manifest = dict(
        **plan["manifest_extra"],
        porter_version=meta["version"],
        porter_abi=meta["abi"],
        symbolic_schema=meta["symbolic_schema"],
        arch=arch,
        torch_version=torch.__version__,
        torch_cuda=torch.version.cuda,
        binary_size=lib_path.stat().st_size,
    )
    (out / "build_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(lib_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda",
        type=Path,
        default=os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"),
        help="CUDA toolkit root; otherwise CUDA_HOME/CUDA_PATH or nvcc on PATH",
    )
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--clean", action="store_true", help="rebuild all objects")
    parser.add_argument(
        "--arch",
        default="auto",
        help="CUDA target architecture ('auto' detects active GPU, or pass e.g. sm_80 / sm_90)",
    )
    parser.add_argument(
        "--no-smoke",
        action="store_true",
        help="skip building the standalone C++ porter_smoke executable",
    )
    parser.add_argument(
        "--install-lib",
        action="store_true",
        help="also copy libporter.so / porter.dll into python/porter/ for packaged installs",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="preflight and print build commands only"
    )
    args = parser.parse_args()
    try:
        import torch

        if not torch.version.cuda:
            raise RuntimeError(
                "A CUDA-enabled PyTorch installation is required (detected CPU-only torch)"
            )
        arch = resolve_arch(args.arch, torch)
        nvcc_on_path = shutil.which("nvcc")
        if args.cuda is None and nvcc_on_path is None:
            raise RuntimeError("Set CUDA_HOME or pass --cuda /path/to/cuda")
        cuda = (args.cuda or Path(nvcc_on_path).parent.parent).expanduser().resolve()
        out = args.build_dir.expanduser().resolve()
        meta = read_version_metadata()
        plan = (
            _plan_windows(out, torch, arch, cuda, meta)
            if sys.platform == "win32"
            else _plan_linux(args, out, torch, arch, cuda, meta)
        )
        _execute_build(args, out, plan, torch, arch, meta)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"PORTER build failed: {exc}\n")


if __name__ == "__main__":
    main()
