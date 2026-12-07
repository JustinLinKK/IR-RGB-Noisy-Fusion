#!/usr/bin/env python3
"""Read the software, power mode and current clock policies without reconfiguration."""

import argparse
from importlib.metadata import version
from pathlib import Path
import benchmark
from replay import io


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    env = benchmark.env()
    gpu = Path("/sys/class/devfreq/17000000.gpu")
    cpu = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    env["sysfs"] = {
        str(path): path.read_text().strip()
        for path in [
            gpu / "governor",
            gpu / "min_freq",
            gpu / "max_freq",
            cpu / "scaling_governor",
            cpu / "scaling_min_freq",
            cpu / "scaling_max_freq",
            Path("/sys/devices/system/cpu/online"),
        ]
        if path.is_file()
    }
    env["cpu"] = benchmark.command("lscpu")
    env["tensorrt"] = version("tensorrt")
    env["packages"] = benchmark.command(
        "dpkg-query", "-W", "nvidia-l4t-core", "libnvinfer10", "libcudnn9-cuda-12"
    )
    io.write(a.out, env)
