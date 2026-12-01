"""Import-time check that a Mac runs arm64 Python. Standard library only."""


def check_macos_arch(sys_platform: str, machine: str) -> None:
    if sys_platform != "darwin" or machine == "arm64":
        return
    raise ImportError(
        "AirLLM on macOS needs Apple silicon (arm64), but this Python reports "
        f"machine {machine!r}. That means an Intel Mac, or a Python running under "
        "Rosetta on Apple silicon. Install a native arm64 Python in a virtual "
        "environment. Check with: python3 -c \"import platform; print(platform.machine())\" "
        "(it must print arm64)."
    )
