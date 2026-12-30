"""Installed size of each environment, plus what a cold start costs with the plain PyPI install."""
import json
import os
import platform
import subprocess
import sys

WORK, OUT, FLAVOUR = os.environ["WORK"], sys.argv[1], sys.argv[2]
with open(OUT, "a") as out:
    for name in sys.argv[3:]:
        site = subprocess.check_output([f"{WORK}/venv/{name}/bin/python", "-c",
                                        "import sysconfig; print(sysconfig.get_paths()['purelib'])"], text=True).strip()
        size = int(subprocess.check_output(["du", "-sm", "--exclude=pip*", os.path.dirname(os.path.dirname(site))],
                                           text=True).split()[0])
        out.write(json.dumps({"engine": name, "mode": "size", "install": FLAVOUR, "mb": size,
                              "arch": platform.machine(), "run": os.environ["GITHUB_RUN_ID"]}) + "\n")
