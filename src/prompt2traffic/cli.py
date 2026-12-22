"""prompt2traffic: type a sentence, get a 3D driving scene, a sketch of it and a realistic video."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import requests

from prompt2traffic import cameras, config, facts, form, picture, sketch, video, writer
from prompt2traffic.world import SceneError


def say(*words):
    print(*words, flush=True)


def _folder(title, wanted):
    if wanted:
        if Path(wanted).exists():
            raise SceneError(
                f"{wanted} already exists. Choose another folder, or change it with 'prompt2traffic edit'."
            )
        return Path(wanted)
    stem = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "scene"
    n, out = 1, Path("runs") / stem
    while out.exists():
        n += 1
        out = Path("runs") / f"{stem}-{n}"
    return out


def _load(folder):
    path = Path(folder) / "scene.json"
    if not path.is_file():
        raise SceneError(f"There is no scene.json in {folder}.")
    try:
        scene = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SceneError(f"{path} is not valid JSON: {e}") from None
    built = form.build(scene)
    return scene, built, cameras.pick(scene.get("cameras"))


def _name(base, camera, chosen, end=".mp4"):
    return base + (f"-{camera.name}" if len(chosen) > 1 else "") + end


def _draw(folder, built, chosen):
    for c in chosen:
        path = Path(folder) / _name("sketch", c, chosen)
        video.save(sketch.frames(built, c), path, (cameras.WIDTH, cameras.HEIGHT))
        say("Sketch:", path)


def _write_scene(model, folder, wish, old=None):
    scene, mistakes = writer.scene(model, wish, old)
    if mistakes:
        say(f"The language model needed {len(mistakes)} correction(s).")
    return scene


def _cameras(args):
    return [json.loads(c) if c.startswith("{") else c for c in args.camera or [cameras.FRONT]]


def new(args, settings):
    model = writer.Writer(settings.writer())
    chosen = _cameras(args)
    cameras.pick(chosen)
    say("Writing the scene ...")
    scene = {**_write_scene(model, None, args.sentence), "cameras": chosen}
    folder = _folder(scene["title"], args.out)
    folder.mkdir(parents=True)
    (folder / "request.txt").write_text(args.sentence + "\n")
    (folder / "scene.json").write_text(json.dumps(scene, indent=1) + "\n")
    say("Scene: ", folder / "scene.json")
    _draw(folder, *_load(folder)[1:])
    return folder


def edit(args, settings):
    folder = Path(args.folder)
    old, _, _ = _load(folder)
    say("Changing the scene ...")
    scene = _write_scene(writer.Writer(settings.writer()), folder, args.change, old)
    shutil.copyfile(folder / "scene.json", folder / "scene.before.json")
    (folder / "scene.json").write_text(json.dumps(scene, indent=1) + "\n")
    with (folder / "request.txt").open("a") as f:
        f.write(args.change + "\n")
    say("Scene: ", folder / "scene.json", "(the old one is scene.before.json)")
    _draw(folder, *_load(folder)[1:])


def draw(args, settings):
    _draw(args.folder, *_load(args.folder)[1:])


def _prompts(folder, scene, built, chosen, settings):
    """The texts for Cosmos. They are written again only when the scene has changed since."""
    path, mark = Path(folder) / "prompts.json", hashlib.sha256(json.dumps(scene, sort_keys=True).encode()).hexdigest()
    if path.is_file():
        kept = json.loads(path.read_text())
        if kept.get("scene") == mark:
            for c in chosen:
                wrong = facts.problems(kept["prompts"][c.name], built, c)
                if wrong:
                    say(f"Note: prompts.json was changed by hand and may not fit the scene. {' '.join(wrong)}")
            return kept["prompts"]
    say("Writing the text for Cosmos ...")
    model = writer.Writer(settings.writer())
    request = Path(folder) / "request.txt"
    wish = request.read_text().strip() if request.is_file() else ""
    prompts = {c.name: writer.prompt(model, built, c, wish)[0] for c in chosen}
    path.write_text(json.dumps({"scene": mark, "prompts": prompts}, indent=1) + "\n")
    say("Text:  ", path)
    return prompts


def make_video(args, settings):
    part, name = settings.video(args.model), args.model or next(iter(settings.data["video"]))
    folder = Path(args.folder)
    scene, built, chosen = _load(folder)
    prompts = _prompts(folder, scene, built, chosen, settings)
    start = None
    if args.start:
        if len(args.start) != len(chosen):
            raise SceneError("Give one starting picture for each camera, in the same order.")
        start = {c.name: p for c, p in zip(chosen, args.start, strict=True)}
    say(f"Making the video ({name}, version {args.seed}). This can take a while ...")
    made = video.generate(part, built, chosen, prompts, args.seed, folder / ".new", start)
    for c in chosen:
        path = folder / _name(f"video-{name}-{args.seed}", c, chosen)
        shutil.move(made[c.name], path)
        say("Video: ", path)
    (folder / ".new").rmdir()


def make(args, settings):
    settings.video(args.model)
    args.folder = new(args, settings)
    make_video(args, settings)


def make_picture(args, settings):
    blender = settings.blender()
    _, built, chosen = _load(args.folder)
    for c in chosen:
        path = Path(args.folder) / _name("start", c, chosen, ".png")
        picture.render(built, path, blender, camera=c, samples=args.samples)
        say("Picture:", path)


def init(args):
    path = Path(args.path)
    if path.exists():
        raise config.ConfigError(f"{path} already exists. It was not changed.")
    path.write_text(config.TEMPLATE.read_text())
    say(f"Wrote {path}. Edit it to say where your models are, then run 'prompt2traffic check'.")


def check(args, settings):
    """Whether everything named in the settings file can be reached."""
    say("Settings:", settings.path)
    good = True

    def test(label, action):
        nonlocal good
        try:
            say(f"  ok       {label}: {action()}")
        except (config.ConfigError, OSError, requests.RequestException, ValueError) as e:
            good = False
            say(
                f"  PROBLEM  {label}: {e if isinstance(e, config.ConfigError) else type(e).__name__ + ' ' + str(e)[:160]}"
            )

    def server(part, root):
        key = config.key(part)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            reply = requests.get(root.rstrip("/") + "/models", timeout=10, headers=headers)
        except requests.RequestException:
            raise config.ConfigError(f"nothing answers at {part['url']}") from None
        reply.raise_for_status()
        names = [m["id"] for m in reply.json()["data"]]
        if part["model"] not in names:
            raise config.ConfigError(f"the server has {', '.join(names)}, not {part['model']}")
        return part["model"]

    def model(quality):
        part = settings.video(quality)
        if part.get("api") == "nvidia":
            config.key(part)
            return f"{part['model']}, key found (not tried, to save your credits)"
        if part.get("api") == "nim":
            try:
                about = requests.get(part["url"].rstrip("/") + "/v1/metadata", timeout=10)
            except requests.RequestException:
                raise config.ConfigError(f"nothing answers at {part['url']}") from None
            if "multiview" not in about.text:
                raise config.ConfigError("this NIM does not run the multiview model (NIM_MODEL_VARIANT=multiview)")
            return "NIM, multiview"
        if "url" in part:
            return server(part, part["url"].rstrip("/") + "/v1")
        found = shutil.which(part["command"][0])
        if not found:
            raise config.ConfigError(f"cannot run {part['command'][0]}")
        return found

    def blender():
        found = shutil.which(settings.blender())
        if not found:
            raise config.ConfigError(f"there is no program at {settings.blender()}")
        return found

    test("writer", lambda: server(settings.writer(), settings.writer()["url"]))
    for quality in settings.data.get("video", {}):
        test(f"video.{quality}", lambda quality=quality: model(quality))
    if "picture" in settings.data:
        test("picture", blender)
    return 0 if good else 1


def parser():
    top = argparse.ArgumentParser(prog="prompt2traffic", description=__doc__)
    top.add_argument("--config", help="settings file (default: ./prompt2traffic.toml, then ~/.config/prompt2traffic/)")
    sub = top.add_subparsers(dest="name", required=True, metavar="COMMAND")

    def add(name, run, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        return p

    def making(p):
        p.add_argument("--model", metavar="NAME", help="which [video.NAME] to use (default: the first one)")
        p.add_argument("--seed", type=int, default=1, help="another number gives another version")
        p.add_argument("--start", action="append", metavar="PICTURE", help="begin the video with this picture")

    def writing(p):
        p.add_argument("sentence", help="what should happen, in quotes")
        p.add_argument("--out", help="folder to create (default: runs/TITLE)")
        p.add_argument("--camera", action="append", help="camera name or JSON description. Repeat for more views.")

    add("init", init, "write an example settings file").add_argument("path", nargs="?", default=config.NAME)
    add("check", check, "test that the models in the settings file can be reached")
    p = add("make", make, "sentence to finished video")
    writing(p)
    making(p)
    writing(add("new", new, "sentence to scene and sketch only, before using the video model"))
    p = add("edit", edit, "change a scene in words")
    p.add_argument("folder")
    p.add_argument("change", help="what to change, in quotes")
    add("sketch", draw, "draw the sketch again, after editing scene.json yourself").add_argument("folder")
    p = add("video", make_video, "make the video of a scene")
    p.add_argument("folder")
    making(p)
    p = add("picture", make_picture, "render a starting picture with Blender (optional)")
    p.add_argument("folder")
    p.add_argument("--samples", type=int, default=96)
    return top


def main():
    args = parser().parse_args()
    try:
        code = init(args) if args.run is init else args.run(args, config.load(args.config))
    except (
        config.ConfigError,
        SceneError,
        writer.WriterError,
        video.VideoError,
        picture.PictureError,
        ValueError,
    ) as e:
        sys.exit(f"prompt2traffic: {e}")
    except KeyboardInterrupt:
        sys.exit("\nprompt2traffic: stopped")
    sys.exit(code if isinstance(code, int) else 0)


if __name__ == "__main__":
    main()
