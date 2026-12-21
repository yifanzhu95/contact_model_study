"""Path adapter: where the recipe finds the repo, its RL assets and the ComFree packages.

Ported from the RL handoff (release rl-handoff-20261215-a2982cfc), where ROOT was
the extracted handoff, assets lived in ROOT/assets and ComFree was vendored in
ROOT/src/vendor. In this repo ROOT is the repository (CONTACT_RL_ROOT, set by
ContactModelStudy/Drivers/train_rl.py), the assets are scenes/rl, and both
ComFree packages are the ones installed in the environment.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys

OUT = Path(__file__).resolve().parent
ROOT = Path(os.environ["CONTACT_RL_ROOT"]).resolve()
P = BANK = ROOT / "scenes" / "rl"
# Where the installed comfree_warp (M6) lives, for the runtime check.
PIN = Path(__import__("importlib.util").util.find_spec("comfree_warp").origin).resolve().parents[1]
R = OLD = OUT
PYTHON = Path(sys.executable)
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(p)


def append(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a') as stream:
        stream.write(json.dumps(x, ensure_ascii=False, allow_nan=False) + '\n')


def environment():
    return os.environ.copy()

def protected():
    return dict(scope="isolated local run")
