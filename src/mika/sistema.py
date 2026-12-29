"""Datos del Mac sin permisos de administrador. Lo que no se puede leer queda en None."""

import re
import subprocess
import sys


def sh(*c, t=8):
    try:
        return subprocess.run(c, capture_output=True, text=True, timeout=t).stdout
    except Exception:
        return ""


def _n(p, s, k=1.0):
    m = re.search(p, s)
    return round(float(m[1].replace(",", ".")) * k, 1) if m else None


def estado(pids):
    s = sh("ps", "-o", "rss=,%cpu=", "-p", ",".join(map(str, pids))).split()
    g = sh("ioreg", "-r", "-d", "1", "-c", "IOAccelerator") if sys.platform == "darwin" else ""
    th = sh("pmset", "-g", "therm") if sys.platform == "darwin" else ""
    return dict(
        ram_mb=round(sum(map(int, s[::2])) / 1024) if s else None,
        cpu_pct=round(sum(float(x.replace(",", ".")) for x in s[1::2]), 1) if s else None,
        gpu_pct=_n(r'"Device Utilization %"=(\d+)', g),
        swap_mb=_n(r"used = ([\d.,]+)M", sh("sysctl", "vm.swapusage") if sys.platform == "darwin" else ""),
        limite_cpu=_n(r"CPU_Speed_Limit\s*=\s*(\d+)", th),
        presion=_n(r"(\d+)", sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level")) if sys.platform == "darwin" else None,
    )


def equipo():
    return dict(
        chip=sh("sysctl", "-n", "machdep.cpu.brand_string").strip() or None,
        ram_gb=_n(r"(\d+)", sh("sysctl", "-n", "hw.memsize"), 2**-30),
        macos=sh("sw_vers", "-productVersion").strip() or None,
        corriente=("sí" if "AC Power" in sh("pmset", "-g", "batt") else "no") if sys.platform == "darwin" else None,
    )
