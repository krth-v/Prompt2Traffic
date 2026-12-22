"""The settings file. It says where the models are, so the program itself never has to know."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

NAME = "prompt2traffic.toml"
HOME = Path("~/.config/prompt2traffic/prompt2traffic.toml")
TEMPLATE = files("prompt2traffic") / "data" / "settings.toml"
APIS = ("nvidia", "vllm-omni", "nim")
ALLOWED = {
    "writer": {"url", "model", "key_env", "key_file", "extra", "timeout_s"},
    "video": {
        "url",
        "api",
        "negative_prompt",
        "model",
        "steps",
        "guidance",
        "shift",
        "max_frames",
        "fps",
        "size",
        "key_env",
        "key_file",
        "timeout_s",
        "command",
    },  # fmt: skip
    "picture": {"blender"},
}


class ConfigError(ValueError):
    pass


@dataclass
class Settings:
    path: Path
    data: dict

    def writer(self):
        part = self._part(self.data.get("writer"), "writer")
        for key in ("url", "model"):
            if not part.get(key):
                raise ConfigError(f"[writer] in {self.path} needs '{key}'.")
        return part

    def video(self, quality=None):
        """One [video.NAME] section. The first one in the file is the default."""
        kinds = self.data.get("video", {})
        quality = quality or next(iter(kinds), "NAME")
        if quality not in kinds:
            raise ConfigError(f"{self.path} has no [video.{quality}]. It has: {', '.join(kinds) or 'none'}.")
        part = self._part(kinds[quality], f"video.{quality}")
        if ("url" in part) == ("command" in part):
            raise ConfigError(f"[video.{quality}] in {self.path} needs either 'url' or 'command', not both.")
        if "url" in part and part.get("api") not in APIS:
            raise ConfigError(f"'api' of [video.{quality}] in {self.path} must be one of: {', '.join(APIS)}.")
        if "url" in part and not part.get("model"):
            raise ConfigError(f"[video.{quality}] in {self.path} needs 'model'.")
        return part

    def blender(self):
        path = self._part(self.data.get("picture"), "picture").get("blender")
        if not path:
            raise ConfigError(f"Set 'blender' under [picture] in {self.path} to use this.")
        return str((self.path.parent / Path(path).expanduser()).resolve())

    def _part(self, part, name):
        if not isinstance(part, dict):
            raise ConfigError(f"{self.path} needs a [{name}] section. 'prompt2traffic init' writes an example.")
        extra = set(part) - ALLOWED[name.split(".")[0]]
        if extra:
            raise ConfigError(f"[{name}] in {self.path} has unknown settings: {', '.join(sorted(extra))}.")
        return part


def key(part):
    """The secret in the variable key_env or the file key_file, or None."""
    if part.get("key_file"):
        path = Path(part["key_file"]).expanduser()
        if not path.is_file():
            raise ConfigError(f"There is no key file at {path}.")
        return path.read_text().strip()
    name = part.get("key_env")
    if not name:
        return None
    if not os.environ.get(name):
        raise ConfigError(f"The environment variable {name} is not set. It should hold your key for {part['url']}.")
    return os.environ[name]


def load(path=None):
    chosen = path or os.environ.get("PROMPT2TRAFFIC_CONFIG")
    places = [Path(chosen).expanduser()] if chosen else [Path(NAME), HOME.expanduser()]
    found = next((p for p in places if p.is_file()), None)
    if found is None:
        raise ConfigError(
            f"No settings file at {' or '.join(map(str, places))}. Run 'prompt2traffic init', then edit the file."
        )
    try:
        return Settings(found.resolve(), tomllib.loads(found.read_text()))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{found} is not valid TOML: {e}") from None
