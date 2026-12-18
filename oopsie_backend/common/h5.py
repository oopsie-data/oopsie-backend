"""Decoding helpers for Oopsie HDF5 attributes and groups."""

from __future__ import annotations

from pathlib import Path

import h5py
from oopsie_dataset.h5 import as_str as _s  # noqa: F401
from oopsie_dataset.h5 import robot_profile as _profile  # noqa: F401

H5_SUFFIXES = (".h5", ".hdf5")


def is_h5(name: str | Path) -> bool:
    """Whether a file name ends in an HDF5 suffix, in any capitalization."""
    return str(name).lower().endswith(H5_SUFFIXES)


def strip_h5_suffix(name: str) -> str:
    """``name`` without its HDF5 suffix, in any capitalization."""
    lower = name.lower()
    for suffix in H5_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return name


def find_h5(root: Path) -> list[Path]:
    """Every HDF5 file under ``root``, sorted."""
    return sorted(p for suffix in H5_SUFFIXES for p in root.rglob(f"*{suffix}", case_sensitive=False))


_ACTION_KEYS = (
    "joint_position",
    "joint_velocity",
    "cartesian_position",
    "cartesian_velocity",
    "gripper_position",
    "gripper_velocity",
    "gripper_binary",
    "base_position",
    "base_velocity",
)


def _attr(g, key):
    return g.attrs[key] if key in g.attrs else None


def _str_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x is not None]
    return []


def _n_timesteps(group):
    if group is None:
        return None
    for k in _ACTION_KEYS:
        ds = group.get(k)
        if isinstance(ds, h5py.Dataset) and ds.shape and ds.shape[0] > 0:
            return int(ds.shape[0])
    return None
