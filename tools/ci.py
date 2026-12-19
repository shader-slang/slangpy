# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Script for running CI tasks.
"""

import os
import sys
import platform
import argparse
import subprocess
import json
import time
from pathlib import Path
from typing import Any, Optional, Union

PROJECT_DIR = Path(__file__).resolve().parent.parent
PYTEST_BASE_TEMP_DIR = PROJECT_DIR / ".temp" / "pytest"
SLANG_DIR = PROJECT_DIR / "slang"

# Network operations against github.com fail transiently (TLS resets, HTTP 403/5xx), and a failure
# while fetching Slang otherwise discards a CI job that has already spent minutes on setup.
# We retry with exponential backoff: 10s, 30s, 90s between the four attempts.
NETWORK_RETRY_ATTEMPTS = 4
NETWORK_RETRY_INITIAL_DELAY_SECONDS = 10


def pytest_command(test_path: str, *args: str) -> list[str]:
    # Pytest clears --basetemp on startup, so keep it in a dedicated repo-local directory.
    PYTEST_BASE_TEMP_DIR.parent.mkdir(exist_ok=True)
    return [sys.executable, "-m", "pytest", test_path, *args, f"--basetemp={PYTEST_BASE_TEMP_DIR}"]


def get_os():
    """
    Return the OS name (windows, linux, macos).
    """
    platform = sys.platform
    if platform == "win32":
        return "windows"
    elif platform == "linux" or platform == "linux2":
        return "linux"
    elif platform == "darwin":
        return "macos"
    else:
        raise NameError(f"Unsupported OS: {sys.platform}")


def get_platform():
    """
    Return the platform name (x86_64, aarch64).
    """
    machine = platform.machine()
    if machine == "x86_64" or machine == "AMD64":
        return "x86_64"
    elif machine == "aarch64" or machine == "arm64" or machine == "ARM64":
        return "aarch64"
    else:
        raise NameError(f"Unsupported platform: {machine}")


def get_default_compiler():
    """
    Return the default compiler name for the current OS (msvc, gcc, clang).
    """
    if get_os() == "windows":
        return "msvc"
    elif get_os() == "linux":
        return "gcc"
    elif get_os() == "macos":
        return "clang"
    else:
        raise NameError(f"Unsupported OS: {get_os()}")


def run_command(
    command: Union[str, list[str]],
    shell: bool = True,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[Path] = None,
):
    if isinstance(command, str):
        command = [command]
    if get_os() == "windows":
        command[0] = command[0].replace("/", "\\")
    if env != None:
        new_env = os.environ.copy()
        new_env.update(env)
        env = new_env
    print(f'Running "{" ".join(command)}" ...')
    sys.stdout.flush()

    if shell:
        command = " ".join(command)

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        universal_newlines=True,
        shell=shell,
        env=env,
        cwd=cwd,
    )
    assert process.stdout is not None

    out = ""
    while True:
        nextline = process.stdout.readline()
        if nextline == "" and process.poll() is not None:
            break
        sys.stdout.write(nextline)
        sys.stdout.flush()
        out += nextline

    process.communicate()
    if process.returncode != 0:
        err = RuntimeError(f'Error running "{command}"')
        err.captured_output = out  # type: ignore[attr-defined]
        raise err

    return out


def run_command_with_retry(
    command: Union[str, list[str]],
    attempts: int = NETWORK_RETRY_ATTEMPTS,
    initial_delay_seconds: float = NETWORK_RETRY_INITIAL_DELAY_SECONDS,
    **kwargs: Any,
):
    """
    Run a command like run_command, but retry with exponential backoff if it fails.

    This is meant for commands whose failures are usually transient network errors, such as
    cloning or fetching from github.com. The last failure is raised once all attempts are used.
    """
    for attempt in range(1, attempts + 1):
        try:
            return run_command(command, **kwargs)
        except RuntimeError:
            if attempt == attempts:
                raise
            delay = initial_delay_seconds * 3 ** (attempt - 1)
            print(f"Attempt {attempt}/{attempts} failed, retrying in {delay:g}s ...")
            sys.stdout.flush()
            time.sleep(delay)


def get_python_env(preset: Optional[str] = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_DIR)
    if preset:
        slang_bin_dir = PROJECT_DIR / "build" / preset / "_deps" / "slang-src" / "bin"
        env["PATH"] = os.pathsep.join((str(slang_bin_dir), env.get("PATH", "")))
    return env


def setup(args: Any):
    if args.os == "windows":
        run_command("./setup.bat")
    else:
        run_command("./setup.sh")


def checkout_slang(args: Any):
    """
    Clone Slang into ./slang and check out the revision that SlangPy is built and tested against.

    The revision comes from the slang_checkout_mode argument: "branch" checks out slang_branch,
    "pr" checks out the head of the pull request slang_pr_number, and "ref" checks out slang_ref
    from the repository slang_repo. Every step that talks to the network is retried, because a
    transient github.com failure here would otherwise fail the whole job. Git runs without a shell
    so that revision names coming from workflow inputs are never interpreted by one.
    """
    mode = args.slang_checkout_mode
    revisions = {
        "branch": args.slang_branch,
        "pr": args.slang_pr_number,
        "ref": args.slang_ref,
    }
    if mode not in revisions:
        raise ValueError(f'Unknown Slang checkout mode "{mode}" (expected branch, pr or ref)')
    if revisions[mode] == "":
        raise ValueError(
            f'Slang checkout mode "{mode}" needs a branch, PR number or ref to check out'
        )

    if mode == "branch":
        repo, fetch_ref, target = "shader-slang/slang", None, args.slang_branch
    elif mode == "pr":
        repo, fetch_ref, target = (
            "shader-slang/slang",
            f"pull/{args.slang_pr_number}/head",
            "FETCH_HEAD",
        )
    else:
        repo, fetch_ref, target = args.slang_repo, args.slang_ref, "FETCH_HEAD"

    # A failed clone removes the directory it created, so each retry starts from scratch.
    run_command_with_retry(
        ["git", "clone", f"https://github.com/{repo}.git", str(SLANG_DIR)], shell=False
    )
    if fetch_ref is not None:
        run_command_with_retry(["git", "fetch", "origin", fetch_ref], shell=False, cwd=SLANG_DIR)
    run_command(["git", "checkout", target], shell=False, cwd=SLANG_DIR)
    run_command_with_retry(
        ["git", "submodule", "update", "--init", "--recursive"], shell=False, cwd=SLANG_DIR
    )


def configure(args: Any):
    cmd = [args.cmake, "--preset", args.preset]
    if "header-validation" in args.flags:
        cmd += ["-DSGL_ENABLE_HEADER_VALIDATION=ON"]
    if "coverage" in args.flags:
        cmd += ["-DSGL_ENABLE_COVERAGE=ON"]
    if "crashpad" in args.flags:
        cmd += ["-DSGL_ENABLE_CRASHPAD=ON"]
    if args.cmake_args != "":
        cmd += args.cmake_args.split()
    run_command(cmd)


def build(args: Any):
    run_command([args.cmake, "--build", f"build/{args.preset}", "--config", args.config])


def unit_test_cpp(args: Any):
    cmd = [f"{args.bin_dir}/sgl_tests"]
    if args.skip_device_tests:
        cmd.append("-skip-device-tests")
    run_command(cmd)


def typing_check_python(args: Any):
    env = get_python_env()
    run_command(f"pyright", env=env)


def unit_test_python(args: Any):
    env = get_python_env(args.preset)
    if args.disable_torch:
        env["SLANGPY_TEST_DISABLE_TORCH"] = "1"
    os.makedirs("reports", exist_ok=True)
    cmd = pytest_command("slangpy/tests", "-vra")
    if args.parallel:
        cmd += ["-n", "auto", "--maxprocesses=4"]
    run_command(cmd, shell=False, env=env)


def test_examples(args: Any):
    env = get_python_env(args.preset)
    cmd = pytest_command("samples/tests", "-vra")
    if args.parallel:
        cmd += ["-n", "auto", "--maxprocesses=4"]
    run_command(cmd, shell=False, env=env)


def benchmark_python(args: Any):
    env = get_python_env()

    # Define available device types per platform
    os_name = get_os()
    if os_name == "windows":
        device_types = ["d3d12", "vulkan", "cuda"]
    elif os_name == "linux":
        device_types = ["vulkan", "cuda"]
    elif os_name == "macos":
        device_types = ["metal"]
    else:
        raise RuntimeError(f"Unsupported OS for benchmarks: {os_name}")

    # If specific device is requested, only run for that device
    if args.device_type:
        if args.device_type == "nodevice":
            device_types = ["nodevice"]
        elif args.device_type not in device_types:
            print(f"Device type {args.device_type} not supported on {os_name}, skipping benchmarks")
            return
        else:
            device_types = [args.device_type]
    else:
        # Run for all device types plus nodevice tests
        device_types = device_types + ["nodevice"]

    api_url = args.api_url if args.api_url is not None else os.environ.get("BENCHVIEW_API_URL")
    failed_devices: list[str] = []
    try:
        # Lock GPU clocks
        if args.lock_gpu_clocks:
            cmd = ["python", str(PROJECT_DIR / "tools/gpu_clock.py"), "lock", "--ratio", "0.7"]
            run_command(cmd)

        # Run benchmarks for each device type
        for device_type in device_types:
            print(f"Running benchmarks for device type: {device_type}")

            cmd = pytest_command("slangpy/benchmarks", "-ra", "--device-types", device_type)
            if api_url is not None:
                cmd += ["--benchmark-submit", args.run_id]
                cmd += ["--benchmark-api-url", api_url]

            try:
                run_command(cmd, shell=False, env=env)
            except Exception as e:
                print(f"Benchmarks failed for device type {device_type}: {e}")
                if args.device_type:  # If specific device requested, fail hard
                    raise
                # Otherwise, track failure and continue with other devices
                failed_devices.append(device_type)

        # Fail if any device types had errors
        if failed_devices:
            raise RuntimeError(f"Benchmarks failed for device type(s): {'; '.join(failed_devices)}")
    finally:
        # Unlock GPU clocks
        if args.lock_gpu_clocks:
            cmd = ["python", str(PROJECT_DIR / "tools/gpu_clock.py"), "unlock"]
            run_command(cmd)


def coverage_report(args: Any):
    if not "coverage" in args.flags:
        print("Coverage flag not set, skipping coverage report.")
    os.makedirs("reports", exist_ok=True)
    run_command(
        [
            "gcovr",
            "-r",
            ".",
            "-f",
            "src/sgl",
            "--gcov-ignore-parse-errors",
            "negative_hits.warn_once_per_file",
            "--html",
            "reports/coverage.html",
        ]
    )


def clean_stale_pip_dirs(args: Any):
    """
    Remove leftover "~*" directories from site-packages.

    When pip cannot delete files of an uninstalled package (e.g. a locked .pyd on Windows), it
    leaves behind a directory with the first character replaced by "~". On persistent runners
    these accumulate and make every pip invocation print "Ignoring invalid distribution" warnings.
    """
    import shutil
    import sysconfig

    for key in ("purelib", "platlib"):
        site_dir = Path(sysconfig.get_paths()[key])
        if not site_dir.is_dir():
            continue
        for entry in site_dir.glob("~*"):
            print(f"Removing stale pip directory: {entry}")
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)


def install_slangpy_torch(args: Any):
    """Install the slangpy-torch extension from source."""
    slangpy_torch_dir = PROJECT_DIR / "src" / "slangpy_torch"
    if not slangpy_torch_dir.exists():
        print(f"slangpy_torch directory not found: {slangpy_torch_dir}")
        return

    # Uninstall any existing slangpy-torch to ensure a clean install
    cmd = [sys.executable, "-m", "pip", "uninstall", "slangpy-torch", "-y"]
    try:
        run_command(cmd)
    except RuntimeError:
        # Ignore errors if package is not installed
        pass

    cmd = [sys.executable, "-m", "pip", "install", "wheel"]
    run_command(cmd)

    # -vvv so pip relays the PEP 517 build-backend's stdio live (a hang isn't
    # a failure, so captured output is never flushed); env vars prevent stdio
    # buffering and any interactive prompt that could wedge the install. On
    # GitHub Actions, wrap the verbose output in a collapsible log group so
    # the normal case stays readable while diagnostics remain one click away.
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-vvv",
        str(slangpy_torch_dir),
        "--no-build-isolation",
    ]
    env = {"PYTHONUNBUFFERED": "1", "PIP_NO_INPUT": "1"}
    in_gha = os.environ.get("GITHUB_ACTIONS") == "true"
    if in_gha:
        print("::group::pip install slangpy-torch (verbose)")
        sys.stdout.flush()
    out = ""
    try:
        out = run_command(cmd, env=env)
    except RuntimeError as e:
        out = getattr(e, "captured_output", "")
        raise
    finally:
        if in_gha:
            print("::endgroup::")
            sys.stdout.flush()
        # Surface pip's own pass/fail summary outside the collapsed group
        # so the result is visible without expanding.
        for line in out.splitlines():
            if line.startswith(("Successfully installed", "ERROR")):
                print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--os", type=str, action="store", help="OS (windows, linux, macos)")
    parser.add_argument("--platform", type=str, action="store", help="Platform (x86_64, aarch64)")
    parser.add_argument("--compiler", type=str, action="store", help="Compiler (msvc, gcc, clang)")
    parser.add_argument("--config", type=str, action="store", help="Config (Release, Debug)")
    parser.add_argument("--python", type=str, action="store", help="Python version")
    parser.add_argument("--flags", type=str, action="store", help="Additional flags")
    parser.add_argument("--cmake-args", type=str, action="store", help="Additional CMake arguments")

    commands = parser.add_subparsers(dest="command", required=True, help="sub-command help")

    parser_setup = commands.add_parser("setup", help="run setup.bat or setup.sh")

    parser_checkout_slang = commands.add_parser(
        "checkout-slang",
        help="clone and check out Slang into ./slang, retrying transient network failures "
        "(selected with the CI_SLANG_* environment variables)",
    )

    parser_configure = commands.add_parser("configure", help="run cmake configure")

    parser_build = commands.add_parser("build", help="run cmake build")

    parser_test_cpp = commands.add_parser("unit-test-cpp", help="run unit tests (c++)")
    parser_test_cpp.add_argument(
        "--skip-device-tests", action="store_true", help="skip tests that require a device"
    )

    parser_typing_check_python = commands.add_parser(
        "typing-check-python", help="run pyright typing checks (python)"
    )

    parser_test_python = commands.add_parser("unit-test-python", help="run unit tests (python)")
    parser_test_python.add_argument(
        "-p", "--parallel", action="store_true", help="run tests in parallel"
    )
    parser_test_python.add_argument(
        "--disable-torch",
        action="store_true",
        help="make torch and slangpy_torch unavailable to the test process",
    )

    parser_test_examples = commands.add_parser("test-examples", help="run examples tests")
    parser_test_examples.add_argument(
        "-p", "--parallel", action="store_true", help="run tests in parallel"
    )

    parser_benchmark_python = commands.add_parser(
        "benchmark-python", help="run benchmarks (python)"
    )
    parser_benchmark_python.add_argument(
        "-r", "--run-id", type=str, required=True, help="Traceable BenchView request ID"
    )
    parser_benchmark_python.add_argument(
        "-u",
        "--api-url",
        type=str,
        help="BenchView base URL; defaults to BENCHVIEW_API_URL and uses BENCHVIEW_API_KEY",
    )
    parser_benchmark_python.add_argument(
        "--device-type",
        type=str,
        help="Specific device type to benchmark (d3d12, vulkan, cuda, metal, nodevice)",
    )
    parser_benchmark_python.add_argument(
        "--lock-gpu-clocks",
        action="store_true",
        help="Lock GPU clocks during benchmarking (requires admin privileges).",
    )

    parser_coverage_report = commands.add_parser("coverage-report", help="generate coverage report")

    parser_clean_stale_pip_dirs = commands.add_parser(
        "clean-stale-pip-dirs", help="remove leftover ~* directories from site-packages"
    )

    parser_install_slangpy_torch = commands.add_parser(
        "install-slangpy-torch", help="install slangpy-torch extension"
    )

    args = parser.parse_args()
    args = vars(args)

    VARS = [
        ("os", "CI_OS", get_os()),
        ("platform", "CI_PLATFORM", get_platform()),
        ("compiler", "CI_COMPILER", get_default_compiler()),
        ("config", "CI_CONFIG", "Debug"),
        ("python", "CI_PYTHON", "3.9"),
        ("flags", "CI_FLAGS", ""),
        ("cmake_args", "CI_CMAKE_ARGS", ""),
        ("slang_checkout_mode", "CI_SLANG_CHECKOUT_MODE", ""),
        ("slang_branch", "CI_SLANG_BRANCH", "master"),
        ("slang_pr_number", "CI_SLANG_PR_NUMBER", ""),
        ("slang_ref", "CI_SLANG_REF", ""),
        ("slang_repo", "CI_SLANG_REPO", "shader-slang/slang"),
    ]

    for var, env_var, default_value in VARS:
        if not var in args or args[var] == None:
            args[var] = os.environ[env_var] if env_var in os.environ else default_value

    # Split flags.
    args["flags"] = args["flags"].split(",") if args["flags"] != "" else []

    # Determine cmake executable path.
    args["cmake"] = {
        "windows": "cmake.exe",
        "linux": "cmake",
        "macos": "cmake",
    }[args["os"]]

    # Determine cmake preset.
    preset = args["os"] + "-" + args["compiler"]
    if args["os"] == "macos":
        if args["platform"] == "x86_64":
            preset = preset.replace("macos", "macos-x64")
        elif args["platform"] == "aarch64":
            preset = preset.replace("macos", "macos-arm64")
    elif args["os"] == "windows" and args["platform"] == "aarch64":
        preset = "windows-arm64-" + args["compiler"]
    args["preset"] = preset

    # Determine binary directory.
    bin_dir = f"./build/{args['preset']}/{args['config']}"
    args["bin_dir"] = bin_dir

    print("CI configuration:")
    print(json.dumps(args, indent=4))

    args = argparse.Namespace(**args)

    {
        "setup": setup,
        "checkout-slang": checkout_slang,
        "configure": configure,
        "build": build,
        "unit-test-cpp": unit_test_cpp,
        "typing-check-python": typing_check_python,
        "unit-test-python": unit_test_python,
        "test-examples": test_examples,
        "benchmark-python": benchmark_python,
        "coverage-report": coverage_report,
        "clean-stale-pip-dirs": clean_stale_pip_dirs,
        "install-slangpy-torch": install_slangpy_torch,
    }[args.command](args)

    return 0


if __name__ == "__main__":
    main()
