"""Turn a sketch and its text into a realistic video, with a Cosmos3 server or with your own program."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
from importlib.resources import files
from itertools import islice, repeat
from pathlib import Path

import imageio_ffmpeg
import requests

from prompt2traffic import cameras, config, sketch
from prompt2traffic.world import FPS

SIZE = (832, 480)


class VideoError(RuntimeError):
    pass


def save(frames, path, size, quality=17):
    """Write raw RGB frames as an MP4 that plays everywhere."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = imageio_ffmpeg.write_frames(
        str(path), size, fps=FPS, codec="libx264", quality=None, macro_block_size=1,
        output_params=["-crf", str(quality), "-movflags", "+faststart"],
    )  # fmt: skip
    out.send(None)
    for frame in frames:
        out.send(frame)
    out.close()
    return path


def read(path):
    """The size of a video and its raw RGB frames."""
    frames = imageio_ffmpeg.read_frames(str(path))
    return next(frames)["size"], frames


def length(built, part):
    """Cosmos needs 4k+1 frames, and some models have a longest video."""
    n = min(built.frames, int(part.get("max_frames", built.frames)))
    return n - (n - 1) % 4


def _filled(frames, count):
    """The frames, with the last one repeated until there are enough."""
    last = b""
    for last in frames:
        count -= 1
        yield last
    yield from repeat(last, count)


def generate(part, built, chosen, prompts, seed, output, pictures=None):
    """Make one video per camera in the folder output. Returns {camera: file}."""
    names = [cameras.nearest(c) for c in chosen]
    if len(set(names)) != len(names):
        raise VideoError("Two cameras look alike to Cosmos. Make their videos in separate runs.")
    count, output = length(built, part), Path(output)
    whole = -(-count // 4) * 4  # NIM asks for sketches that are a multiple of four long
    with tempfile.TemporaryDirectory() as temporary:
        job, made = Path(temporary) / "job", Path(temporary) / "result"
        made.mkdir()
        for c in chosen:
            drawn = sketch.frames(built, c, min(whole, built.frames))
            save(_filled(drawn, whole), job / "sketch" / f"{c.name}.mp4", (cameras.WIDTH, cameras.HEIGHT), 8)
        entries = []
        for c, known in zip(chosen, names, strict=True):
            entry = dict(name=c.name, identity=known, prompt=prompts[c.name], sketch=f"sketch/{c.name}.mp4")
            if pictures:
                source = Path(pictures[c.name])
                entry["picture"] = f"picture-{c.name}{source.suffix}"
                shutil.copyfile(source, job / entry["picture"])
            entries.append(entry)
        plan = dict(frames=count, fps=FPS, size=SIZE, seed=int(seed), cameras=entries)
        (job / "job.json").write_text(json.dumps(plan, indent=1))
        makers = {"vllm-omni": _omni, "nim": _nim}
        (_command if "command" in part else makers[part.get("api", "vllm-omni")])(part, job, plan, made)
        done = {}
        output.mkdir(parents=True, exist_ok=True)
        for c in chosen:
            if not (made / f"{c.name}.mp4").is_file():
                raise VideoError(f"No video came back for {c.name}.")
            done[c.name] = Path(shutil.move(made / f"{c.name}.mp4", output / f"{c.name}.mp4"))
    return done


def _command(part, job, plan, made):
    """Your own program. It reads the job folder and writes CAMERA.mp4 files into the result folder."""
    words = [w.replace("{job}", str(job)).replace("{result}", str(made)) for w in part["command"]]
    try:
        code = subprocess.run(words, check=False).returncode
    except OSError as e:
        raise VideoError(f"Could not start {words[0]}: {e.strerror}.") from None
    if code:
        raise VideoError(f"{words[0]} stopped with error {code}.")


def _post(part, path, **request):
    url, key = part["url"].rstrip("/"), config.key(part)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        reply = requests.post(url + path, headers=headers, timeout=part.get("timeout_s", 14400), **request)
    except requests.RequestException as e:
        raise VideoError(f"No answer from the video server at {url} ({type(e).__name__}).") from None
    if not reply.ok:
        raise VideoError(f"The video server at {url} said {reply.status_code}: {reply.text[:600]}")
    return reply


def _avoid(part):
    """The negative prompt. A model that runs without guidance cannot use one."""
    return part.get("negative_prompt", (files("prompt2traffic") / "data" / "negative_prompt.txt").read_text().strip())


def _kind(name):
    return {".mp4": "video/mp4", ".png": "image/png", ".webp": "image/webp"}.get(
        Path(name).suffix.lower(), "image/jpeg"
    )


def _omni(part, job, plan, made):
    """NVIDIA's standard server, vLLM-Omni. The request follows the examples on the two model cards."""
    views, uploads = [], []

    def upload(name):
        uploads.append(("input_references", (Path(name).name, (job / name).read_bytes(), _kind(name))))
        return len(uploads) - 1

    for c in plan["cameras"]:
        view = dict(camera_key=c["identity"], prompt=c["prompt"], control_reference_index=upload(c["sketch"]))
        if "picture" in c:
            view["vision_reference_index"] = upload(c["picture"])
        views.append(view)
    multiview = {"views": views} | ({"condition_video_as_image": True} if "picture" in plan["cameras"][0] else {})
    extra = dict(wsm={}, multiview=multiview, resolution="480", aspect_ratio="16,9")
    guidance = part.get("guidance", 1)
    if guidance > 1:
        extra["per_view_negative_prompt"] = _avoid(part)
    data = dict(
        model=part["model"], prompt=views[0]["prompt"], size=f"{SIZE[0]}x{SIZE[1]}", num_frames=plan["frames"],
        fps=FPS, num_inference_steps=part.get("steps", 4), guidance_scale=guidance, seed=plan["seed"],
        extra_params=json.dumps(extra),
    )  # fmt: skip
    if "shift" in part:
        data["flow_shift"] = part["shift"]
    whole = made / "whole.mp4"
    whole.write_bytes(_post(part, "/v1/videos/sync", data=data, files=uploads).content)
    # One long video comes back: every frame of the first camera, then the second, and so on.
    size, frames = read(whole)
    for c in plan["cameras"]:
        own = list(islice(frames, plan["frames"]))
        if len(own) != plan["frames"]:
            raise VideoError("The server sent back too few frames.")
        save(own, made / f"{c['name']}.mp4", size)
    frames.close()
    whole.unlink()


def _nim(part, job, plan, made):
    """NVIDIA's Cosmos3 NIM with its multiview model."""

    def inline(name):
        return f"data:{_kind(name)};base64,{base64.b64encode((job / name).read_bytes()).decode()}"

    views = [
        dict(camera_key=c["identity"], prompt=c["prompt"], control=inline(c["sketch"]))
        | ({"vision": inline(c["picture"])} if "picture" in c else {})
        for c in plan["cameras"]
    ]
    body = dict(
        model_mode="image2video" if "picture" in plan["cameras"][0] else "text2video", seed=plan["seed"],
        resolution="480", num_frames=plan["frames"], num_inference_steps=part.get("steps", 35),
        guidance_scale=part.get("guidance", 3), flow_shift=part.get("shift", 10),
        multiview=dict(output_modality="camera", per_view_negative_prompt=_avoid(part), views=views),
    )  # fmt: skip
    try:
        videos = _post(part, "/v1/infer", json=body).json()["multiview"]["videos"]
    except (KeyError, TypeError, ValueError):
        raise VideoError("The NIM's answer holds no videos.") from None
    names = {c["identity"]: c["name"] for c in plan["cameras"]}
    for v in videos:
        (made / f"{names[v['camera_key']]}.mp4").write_bytes(base64.b64decode(v["b64_video"]))
