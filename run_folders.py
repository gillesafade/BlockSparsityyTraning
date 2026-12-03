"""Log folders of test.py and test_user.py: logs-<MACHINE>-<kind>-<ID>, next to this file.

Each test.py run creates a pair with a new ID, both holding the dense model it trained:
  logs-<MACHINE>-dense-<ID>   kept as it is
  logs-<MACHINE>-sparse-<ID>  the copy test_user.py sparsifies, overwritten by each call
MACHINE only names the folders. Which folder a script loads from and saves to is
decided in the script.
"""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))


def _folders(machine):
    """[(id, kind, path)] of the existing log folders of this machine, oldest first."""
    pattern = re.compile(r"^logs-%s-(dense|sparse)-(\d+)$" % re.escape(machine))
    found = []
    for name in os.listdir(ROOT):
        m = pattern.match(name)
        if m and os.path.isdir(os.path.join(ROOT, name)):
            found.append((int(m.group(2)), m.group(1), os.path.join(ROOT, name)))
    return sorted(found)


def _saved(folder, names):
    """First of the weight files `names` saved in folder, or None."""
    for n in names:
        if os.path.exists(os.path.join(folder, n + ".index")):
            return n
    return None


def latest(machine, kind, names=("my_weights.model",)):
    """(id, folder, file) of the newest <kind> folder holding one of the weight files
    `names` (tried in order), or (None, None, None)."""
    for i, k, folder in reversed(_folders(machine)):
        weights = _saved(folder, names) if k == kind else None
        if weights is not None:
            return i, folder, weights
    return None, None, None


def load_source(load_from, names=("my_weights.model",)):
    """(folder, file) of the weights saved in load_from: a folder name next to this
    file or a full path (old-layout folders such as logs-xsjfislx31 work too)."""
    folder = os.path.join(ROOT, load_from)
    weights = _saved(folder, names)
    if weights is None:
        raise FileNotFoundError("load_from=%s: none of %s in %s" % (load_from, list(names), folder))
    return folder, weights


def new_folders(machine, kinds):
    """Create logs-<machine>-<kind>-<ID> for each kind, all with the same ID = 1 + the
    highest existing ID, and return their paths."""
    ids = [i for i, _, _ in _folders(machine)]
    paths = [os.path.join(ROOT, "logs-%s-%s-%d" % (machine, kind, max(ids) + 1 if ids else 0))
             for kind in kinds]
    for p in paths:
        os.makedirs(p)  # raises if it exists
    return paths
