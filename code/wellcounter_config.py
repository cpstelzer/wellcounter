import copy
import os
import yaml


_cached_config = None
_cached_path = None


def load_config(config_path: str = "wellcounter_config.yml") -> dict:
    """Load the YAML configuration once and return a deep-copied dictionary.

    The configuration is cached after the first read to avoid repeated disk
    access. A deep copy is returned to protect the cached baseline from
    runtime mutation.
    """
    global _cached_config, _cached_path
    if _cached_config is None or _cached_path != config_path:
        with open(config_path, "r") as config_file:
            loaded = yaml.safe_load(config_file)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError("Configuration file must contain a YAML mapping at the top level.")
        _cached_config = loaded
        _cached_path = config_path
    return copy.deepcopy(_cached_config)


def sample_output_dir(run_folder_path, output_dir=None, suffix: str = "particle_analysis") -> str:
    """Return the folder for one sample's output files (images and tables).

    If ``output_dir`` is given it is used as is; the experiment script passes
    ``<run folder>/samples/<sample>`` so that nothing is written next to the
    raw data. Without it the folder sits next to the sample folder as
    ``<sample>_<suffix>``, as in earlier versions.
    """
    if output_dir:
        return os.fspath(output_dir)
    run_folder = os.fspath(run_folder_path).rstrip("/\\")
    return os.path.join(os.path.dirname(run_folder), f"{os.path.basename(run_folder)}_{suffix}")


def resolve_save_outputs(config, save_outputs=None, key: str = "particle_detection") -> bool:
    """Decide whether to write output files.

    An explicit ``save_outputs`` (True/False) wins; ``None`` falls back to
    ``config['outputs'][key]`` from ``wellcounter_config.yml``.
    """
    if save_outputs is not None:
        return bool(save_outputs)
    return bool((config or {}).get("outputs", {}).get(key, False))
