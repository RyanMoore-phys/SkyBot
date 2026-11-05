"""Container asset paths without changing the learner's configuration semantics."""
import copy
from pathlib import Path, PurePosixPath


def doom_games(config):
    if not isinstance(config, dict):
        raise ValueError("composed Doom config must be a mapping")
    parallel = config.get("parallel_envs") or {}
    streams = parallel.get("streams") if isinstance(parallel, dict) else None
    if not isinstance(streams, list) or not streams:
        raise ValueError("composed Doom config requires parallel_envs.streams")
    games = []
    for stream in streams:
        if (not isinstance(stream, dict) or stream.get("backend") != "vizdoom"
                or not isinstance(stream.get("game_cfg"), dict)):
            raise ValueError("Doom container profile requires composed ViZDoom streams only")
        game = stream["game_cfg"]
        if not isinstance(game.get("rom"), str) or not game["rom"]:
            raise ValueError("each Doom stream requires an explicit ROM path")
        games.append(game)
    return games


def prepare_doom_config(config, assets_root="/assets"):
    """Return a copy with ROMs under the container mount; run before hashing.

    Repository roms/doom/a.wad becomes /assets/doom/a.wad. Existing absolute
    paths must already be under the selected mount. No filesystem is accessed.
    """
    root = PurePosixPath(assets_root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("assets root must be an absolute container path without traversal")
    result = copy.deepcopy(config)
    for game in doom_games(result):
        path = PurePosixPath(game["rom"])
        if not path.parts or ".." in path.parts:
            raise ValueError("ROM path traversal is not allowed")
        if path.is_absolute():
            try:
                relative = path.relative_to(root)
            except ValueError as error:
                raise ValueError("absolute ROM must be under the container assets root") from error
        else:
            relative = path.relative_to("roms") if path.parts[0] == "roms" else path
        if not relative.parts:
            raise ValueError("ROM path must name a file")
        game["rom"] = str(root / relative)
    return result


def preflight_doom_assets(config):
    """Refuse before allocating a workspace or launching if any WAD is absent.

    This checks file availability, not WAD format, licensing or renderer health.
    Paths stay exactly as hashed/approved; the worker never rewrites them.
    """
    for game in doom_games(config):
        path = Path(game["rom"])
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("Doom ROM must use an absolute asset path; prepare the config before hashing")
        if not path.is_file():
            raise ValueError("configured Doom ROM is missing or is not a regular file")
        try:
            with path.open("rb") as stream:
                if not stream.read(1):
                    raise ValueError("configured Doom ROM is empty")
        except OSError as error:
            raise ValueError("configured Doom ROM is unreadable") from error
