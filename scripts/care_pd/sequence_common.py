"""External files, network adapter, determinism and hashing for the sequence and tuning commands.

Nothing here downloads anything. Three third-party files can be needed. Each is supplied by the user as an explicit
path, is checked against a pinned SHA-256 before it is opened, and is refused unless the user has confirmed that they
hold the rights to use it (--accept-third-party-terms on the command line):

  SMPL_NEUTRAL.npz               SMPL neutral body model: template, skinning weights, pose blend shapes
  J_regressor_h36m_correct.npy   regressor from SMPL vertices to the 17 Human3.6M joints
  MB_release/latest_epoch.bin    MotionBERT pretrained checkpoint

Three components are not distributed here: the networks CTR-GCN (family M02) and SkateFormer (family M04), and the
MultiROCKET transform (family M08). register_network() accepts a Python file written or obtained by the user instead.
See docs/sequence_protocol.md for its interface.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import traceback

import numpy as np

import release_context as X

ASSET_SHA256 = {
    "SMPL_NEUTRAL.npz": "064ec8db4c29c13a5d5680effd378d0080a52702978272edae08854320455f2e",
    "J_regressor_h36m_correct.npy": "1835d64133d5f66bd80a814ab1c1dc0900ef01950f568320acf5f9390c1f2c8c",
    "MB_release/latest_epoch.bin": "02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8",
}
VERSIONS = {"numpy": "1.26.4", "scipy": "1.16.0", "sklearn": "1.6.1", "torch": "2.9.1"}
ADAPTER_FAMILIES = ("M02", "M04", "M08")
_PATHS, _TERMS, _NETWORKS, _MODULES = {}, {"accepted": False}, {}, {}


class PreflightError(RuntimeError):
    pass


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def use_assets(paths, terms_accepted):
    """Register user paths ({asset name: path}). terms_accepted must be the user's own explicit confirmation."""
    for key, path in paths.items():
        if key not in ASSET_SHA256:
            raise PreflightError("ASSET_UNKNOWN:" + str(key))
        if path is not None:
            _PATHS[key] = X.outside_repo(path)
    _TERMS["accepted"] = terms_accepted is True


def asset_path(key):
    """Path of a registered third-party file. Terms are checked before the path, and the hash before any parsing."""
    if not _TERMS["accepted"]:
        raise PreflightError("THIRD_PARTY_TERMS_NOT_ACCEPTED:" + key)
    path = _PATHS.get(key)
    if path is None or not path.is_file():
        raise PreflightError("ASSET_PATH_MISSING:" + key)
    if sha256_file(path) != ASSET_SHA256[key]:
        raise PreflightError("ASSET_SHA256_MISMATCH:" + key)
    return path


def register_network(family, path):
    """Use a local Python file for an adapter family. The file is executed, so it must be trusted."""
    if family not in ADAPTER_FAMILIES:
        raise PreflightError("NETWORK_FAMILY:" + str(family))
    path = X.outside_repo(path)
    if not path.is_file():
        raise PreflightError("NETWORK_MODULE_MISSING:" + family)
    _NETWORKS[family] = (path, sha256_file(path))


def network_sha256(family):
    return _NETWORKS[family][1] if family in _NETWORKS else None


def module_hashes():
    return {f: network_sha256(f) for f in ADAPTER_FAMILIES if f in _NETWORKS}


def user_call(family, fn, *args, **kw):
    """Run code of the user's module. An error in it stops the command with a message that names the error and, if the
    error comes from the module, the line in the user's file."""
    try:
        return fn(*args, **kw)
    except Exception as e:
        path = str(_NETWORKS[family][0])
        lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == path]
        if isinstance(e, SyntaxError) and e.filename == path:
            lines.append(e.lineno)
        where = f" at line {lines[-1]}" if lines else ""
        raise PreflightError(f"NETWORK_MODULE_FAILED:{family}:{type(e).__name__}{where}: {str(e)[:200]}") from e


def check_logits(module, inputs, output):
    """Forward hook of a user network: one row of three scores per window."""
    if getattr(output, "shape", None) != (inputs[0].shape[0], 3):
        raise PreflightError("NETWORK_MODULE_OUTPUT_SHAPE: a network must return (N, 3)")


def build_network(family, **kw):
    """build(**kw) of the registered file. M02 and M04: a torch module with forward(x (N, 3, T, 24), mask (N, T)) -> (N, 3).
    M08: an object with fit(train_windows, run_seed) and transform(X (n, C, L)) -> (n, F). The file is executed once."""
    if family not in _NETWORKS:
        raise PreflightError("NETWORK_NOT_DISTRIBUTED:" + family + ": pass a module with --network-module")
    path, sha = _NETWORKS[family]
    if sha256_file(path) != sha:
        raise PreflightError("NETWORK_MODULE_CHANGED:" + family)
    if (family, path, sha) not in _MODULES:
        spec = importlib.util.spec_from_file_location("user_network_" + family.lower(), path)
        module = importlib.util.module_from_spec(spec)
        user_call(family, spec.loader.exec_module, module)
        _MODULES[family, path, sha] = module
    module = _MODULES[family, path, sha]
    if not callable(getattr(module, "build", None)):
        raise PreflightError("NETWORK_MODULE_WITHOUT_BUILD:" + family)
    built = user_call(family, module.build, **kw)
    if family != "M08":
        if not hasattr(built, "register_forward_hook"):
            raise PreflightError("NETWORK_MODULE_OUTPUT:" + family + ": build() must return a torch.nn.Module")
        built.register_forward_hook(check_logits)
    return built


def versions():
    import scipy
    import sklearn
    out = {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    try:
        out["torch"] = __import__("torch").__version__
    except ImportError:
        out["torch"] = None
    return out


def check_versions(need=("numpy", "scipy", "sklearn", "torch")):
    """Exact pinned versions; the local build tag of torch (for example +cu128 or +cpu) is not compared."""
    got = versions()
    bad = [k for k in need if (got[k] or "").split("+")[0] != VERSIONS[k]]
    if bad:
        raise PreflightError("PACKAGE_VERSIONS:" + ",".join(bad))
    return got


def set_determinism(seed=None):
    """float32 without TF32, deterministic algorithms as errors, cudnn.benchmark off."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    if seed is not None:
        torch.manual_seed(int(seed))


def jclean(o):
    """JSON-safe conversion (numpy scalars and arrays). Non-finite floats are kept, so writers can refuse them."""
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, np.ndarray):
        return jclean(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
