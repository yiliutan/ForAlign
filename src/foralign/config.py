"""Read TOML paths relative to the plot file, independent of the working directory."""

from dataclasses import asdict, fields
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .fine import FineConfig
from .matching import MatchConfig
from .pipeline import DLS_DEFAULT, TLS_DEFAULT
from .stems import StemConfig


def _config(kind, table, label):
    extra = set(table) - {f.name for f in fields(kind)}
    if extra:
        raise ValueError(f"Unknown settings in [{label}]: {', '.join(sorted(extra))}")
    try:
        return kind(**table)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid [{label}] settings: {exc}") from exc


def read_config(path: Path, *, refine: bool) -> tuple[dict, dict]:
    """Return input paths and typed keyword arguments for register()."""
    with path.open("rb") as file:
        tables = tomllib.load(file)
    unknown = set(tables) - {"dls", "tls", "matching", "fine"}
    if unknown:
        raise ValueError(f"Unknown sections: {', '.join(sorted(unknown))}")
    if any(not isinstance(section, dict) for section in tables.values()):
        raise ValueError("Use TOML tables [dls], [tls], [matching] and [fine]")
    paths = {}
    options = {}
    for name, defaults in (("dls", DLS_DEFAULT), ("tls", TLS_DEFAULT)):
        table = tables.get(name, {}).copy()
        for category in ("ground", "offground"):
            filename = table.pop(category, None)
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError(f"Missing file name for [{name}] {category}")
            paths[f"{name}_{category}"] = path.parent / Path(filename).expanduser()
        options[f"{name}_config"] = _config(StemConfig, asdict(defaults) | table, name)
    options["matching"] = _config(MatchConfig, tables.get("matching", {}), "matching")
    fine = _config(FineConfig, tables.get("fine", {}), "fine")
    options["fine"] = fine if refine else None
    return paths, options
