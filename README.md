# Prompt2Traffic

Type a sentence. Get an exact 3D driving scene, a sketch of it, and a realistic video.

[![A sketch of traffic turns into a realistic driving video](docs/demo.webp)](docs/demo.mp4)

*The sketch decides where everything is. Cosmos3 makes it look real. Click for the full-quality video. The model here is
Cosmos3-Nano-Sim-Auto on our own GPU, with no starting picture, and both scenes were written by hand. They are in
[`examples/`](examples). NVIDIA's hosted model is a different one, so its videos will look different.*

> **Early version, not finished.** See [Status](#status) for what has and has not been tested.

```bash
prompt2traffic make "a taxi cuts in front of me in the rain and brakes"
```

Prompt2Traffic has two parts. You can use the second one alone.

- **A. The sentence-to-video pipeline** runs from your sentence to the finished video. It uses a language model and
  NVIDIA's Cosmos3 video model. By default both run on NVIDIA's servers, so you only need a key.
- **B. The sketching software** turns a scene description into exact 3D and draws the sketch that steers Cosmos3.
  **It needs no NVIDIA GPU, and no GPU at all.** Ten seconds of sketch take about four seconds on a laptop.

![The two parts of Prompt2Traffic](docs/figures/overview.png)

## Part A: from sentence to video

1. **Scene.** A language model turns the sentence into a *scene form*: a short JSON file with the road, the traffic, the
   weather and the light. The form holds no coordinates, because language models are bad at them.
2. **Scene check.** Code builds the scene and refuses what is impossible: cars that touch, bends that are too tight,
   braking that no tyre can deliver. It says what is wrong in words, and the model corrects its own form.
3. **Sketch.** Part B draws the scene as the camera would see it.
4. **Text.** Code lists the *facts*: what the camera sees, where, and when. The language model writes them up as a
   description, following fixed [rules](src/prompt2traffic/data/constitution.md). A second check refuses text that leaves out
   something visible or adds something that is not there.
5. **Video.** Cosmos3 receives the sketch and the text. The sketch decides where everything is. The text decides what it
   looks like.

![Sketches and the videos made from them](docs/figures/results.png)

*Top: sketches drawn by this software. Bottom: the same moments in the finished videos.*

## Part B: the sketching software

A sketch is a video of coloured boxes and lines on black. NVIDIA calls it a World Scenario Map, and Cosmos3 was trained
to follow it. Prompt2Traffic draws it with plain Python, in the colours, line widths and shading of NVIDIA's own renderer.
No simulator is involved, so any road, any traffic and any camera can be described.

![How a sketch is made](docs/figures/sketching.png)

**(a) The scene.** A road is a list of pieces, each with a length, a turn and a climb. The turn gives the curvature
$\kappa(s)$ at distance $s$ along the road, and adding it up gives the heading $\psi$ and the middle line $\mathbf{c}$:

$$\psi(s)=\int_0^s \kappa(u)\,du, \qquad \mathbf{c}(s)=\int_0^s \big(\cos\psi(u),\ \sin\psi(u),\ z'(u)\big)\,du .$$

Everything on the road has a distance $s_i$ along it and a distance $d_i$ to the left of the middle, so its position is
$\mathbf{p}_i(t)=\mathbf{c}(s_i(t))+d_i(t)\,\mathbf{n}(s_i(t))$, where $\mathbf{n}$ points left. A car in a lane stays in
that lane through every bend.

**(b) Motion.** Changes of speed and lane follow a smooth curve, $\sigma(u)=10u^3-15u^4+6u^5$, with no jumps in speed or
acceleration.

**(c) Lens.** Each point is moved into the camera's frame and through its real lens. A car camera with a 120 degree view
bends straight lines, and a simple pinhole model would put things near the edge in the wrong place. The ordinary car
cameras Cosmos3 knows are included, and you can describe your own. Its fisheye cameras are not supported yet.

**(d) Drawing.** Lines are drawn first and then boxes, the far ones before the near ones, with several processor cores at
once.

## Install

```bash
pip install .            # Python 3.11 or newer
prompt2traffic init      # writes prompt2traffic.toml, the settings file
export NVIDIA_API_KEY=…  # your key from https://build.nvidia.com
prompt2traffic check
```

Every command except `init` needs the settings file. It is looked for in this order: `--config FILE`,
`$PROMPT2TRAFFIC_CONFIG`, `./prompt2traffic.toml`, `~/.config/prompt2traffic/prompt2traffic.toml`. It says where the
models are and never holds a key, only the name of the variable or file that does.

To try part B alone, no key and no model are needed:

```bash
mkdir -p runs/deer && cp examples/deer-on-a-hill-road.json runs/deer/scene.json
prompt2traffic sketch runs/deer
```

## Where the models run

| Section in the settings | Model | Where |
| --- | --- | --- |
| `[writer]` | any language model with the OpenAI chat format; by default Qwen4 35B, an open model | NVIDIA's servers |
| `[video.nvidia]`, the default | [Cosmos3-Nano](https://build.nvidia.com/nvidia/cosmos3-nano) | NVIDIA's servers |
| `[video.sim-auto]` | [Cosmos3-Nano-Sim-Auto](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto), made for driving, fast | a server you start |
| `[video.transfer-auto]` | [Cosmos3-Nano-Transfer-Auto](https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto), made for driving, slower | a server you start |

Choose a video model with `--model sim-auto`. Your sentence, the sketch and the text are sent to whichever server you
choose.

**NVIDIA's servers.** This is a trial service with NVIDIA's own terms and limits. It screens what you send, and its videos
carry an invisible SynthID watermark. It makes ten pictures a second, one camera at a time, and does not take a seed.
NVIDIA does not host the two models made for driving.

**A server you start.** These are NVIDIA's commands for a Linux machine with an NVIDIA GPU and Docker.

```bash
# Cosmos3-Nano-Sim-Auto
docker run --runtime nvidia --gpus all --ipc=host -e HF_TOKEN -p 127.0.0.1:8000:8000 \
  -e VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600 -e VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600 \
  -v ~/.cache/huggingface:/root/.cache/huggingface vllm/vllm-omni:cosmos3 \
  vllm serve nvidia/Cosmos3-Nano-Sim-Auto --omni --model-class-name Cosmos3NanoSimAutoPipeline \
  --deploy-config /app/vllm-omni/vllm_omni/deploy/cosmos3_nano_sim_auto.yaml \
  --no-guardrails --host 0.0.0.0 --port 8000 --init-timeout 1800

# Cosmos3-Nano-Transfer-Auto
docker run --runtime nvidia --gpus all --ipc=host -e HF_TOKEN -p 127.0.0.1:8002:8000 \
  -e VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400 -e VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=14400 \
  -v ~/.cache/huggingface:/root/.cache/huggingface vllm/vllm-omni:cosmos3 \
  vllm serve nvidia/Cosmos3-Nano-Transfer-Auto --omni --model-class-name Cosmos3MultiviewPipeline \
  --no-guardrails --host 0.0.0.0 --port 8000 --init-timeout 1800
```

`--no-guardrails` turns off the servers' own safety filters, as in NVIDIA's examples. Leave it out to keep them.
NVIDIA's Cosmos3 NIM with `NIM_MODEL_VARIANT=multiview` also serves Transfer-Auto. Set `api = "nim"` to use it.

**Something else**, such as another video model: give a command in place of `url`.

```toml
[video.mine]
command = ["./my_program.sh", "{job}", "{result}"]
```

`{job}` is a folder to read. Its `job.json` holds `frames`, `fps`, `size`, `seed` and a list of `cameras`. Each camera has
a `name`, the `identity` Cosmos3 knows it by, its `prompt`, its `sketch` (an MP4 in the same folder) and sometimes a
starting `picture`. Write one `NAME.mp4` per camera into `{result}` and exit with 0.

## Commands

| Command | What it does |
| --- | --- |
| `make "SENTENCE"` | everything, from sentence to video |
| `new "SENTENCE"` | scene and sketch only, to check before using the video model |
| `edit FOLDER "make the taxi closer"` | changes a scene in words |
| `sketch FOLDER` | draws the sketch again after you edited `scene.json` yourself |
| `video FOLDER` | makes the video. `--model NAME`, `--seed 2` and `--start PICTURE` are optional |
| `picture FOLDER` | renders a plain starting picture with [Blender](https://www.blender.org) 5.1, if you have it |

Each scene has its own folder with `scene.json`, `sketch.mp4`, `prompts.json` and the videos. Both JSON files can be
edited by hand. The text is written again only when the scene has changed.

Videos usually look more real **without** a starting picture, because Cosmos3 copies the simple look of a rendered one.

## What a scene can hold

Distances are metres along the road from where our car starts. Lanes count from the middle of the road: 1, 2, ... go our
way, -1, -2, ... come towards us. [`form.py`](src/prompt2traffic/form.py) lists every field.

- **Road:** lanes, bends, hills, median, edges, crosswalks, stop lines, signs, traffic lights with timing, lamps.
- **Traffic:** cars, vans, trucks, buses, bikes, people, animals and objects that drive, park, change lane or cross.
- **Cameras:** `--camera camera_rear_tele_30fov`, or your own:
  `--camera '{"name": "side", "yaw_deg": 60, "fov_deg": 90, "up_m": 1.5}'`. Cosmos3 was not trained on other views, so
  expect less from them.

## Status

| | |
| --- | --- |
| Sketches | Compared with NVIDIA's renderer on three scenes. Cosmos3 followed both kinds equally well on two. |
| Sim-Auto | Tested on three scenes through NVIDIA's own Python framework, given as a `command`. |
| NVIDIA's hosted Cosmos3-Nano | Requests pass NVIDIA's published request check. **Not yet tested with a key.** |
| Standard server (vLLM-Omni) | Requests follow NVIDIA's examples. **Not yet tested with a running server.** |
| NIM | Requests pass NVIDIA's published request check. **Not yet tested with a running server.** |
| Sentence to scene | **Not yet tested with a real language model.** |

Known limits:

- No turning at junctions, and no roundabouts.
- Positions and timing follow the sketch well. Colours and light come from the text and are less reliable.
- A vehicle that leaves the picture can come back looking different.

## Development

```bash
python -m unittest discover -s tests     # no GPU and no network needed
sh docs/figures/build.sh                 # redraws the figures with LaTeX
```

## Licence

Apache 2.0, see [LICENSE](LICENSE). A few files come from NVIDIA under the OpenMDW 1.1 licence: the camera calibration and
the negative prompt. The look of the sketch follows NVIDIA's renderer. [NOTICE](NOTICE) has the details. The Cosmos3 models
are not included and have their own licences.
