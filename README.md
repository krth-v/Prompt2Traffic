# Prompt2Traffic

Prompt2Traffic turns a sentence into a realistic driving video. It builds the scene in 3D and draws it as a sketch, which
NVIDIA's Cosmos3 then follows to make the video.

[![A sketch of traffic turns into a realistic driving video](docs/demo.webp)](docs/demo.mp4)

*Cosmos3-Nano-Sim-Auto made both videos from sketches drawn by this software, in about two and a half minutes each on one
RTX A6000. The scene files behind them were written directly, because the step from sentence to scene has not been tested
with a real language model yet. NVIDIA's hosted model is a different one, so expect its videos to look different. Click
the picture for the full-quality version.*

> This is an early version. [Status](#status) says what has been tested so far.

```bash
prompt2traffic make "a taxi cuts in front of me in the rain and brakes"
```

The software comes in two parts. Part A is the pipeline from sentence to video, which needs a language model and a video
model. Both run on NVIDIA's servers unless you change the settings, so you only have to bring an API key. Part B is the
sketching software, and it also works alone. **You do not need an NVIDIA GPU to use the sketching software.** It runs on
the CPU, and a laptop draws ten seconds of sketch in about four seconds.

![The two parts of Prompt2Traffic](docs/figures/overview.png)

## Part A: from sentence to video

Language models are bad at coordinates, so this one never writes any. It fills in a short JSON form that describes the
road and the traffic with simple distances and speeds, and code turns the form into 3D. The code also checks the scene. If
two cars touch, or a car would have to brake harder than its tires allow, the model is told what is wrong in words and
has to correct its own form.

Once the scene passes, Part B draws the sketch. Cosmos3 also needs a written description of the video. Code lists what the
camera sees and when, and the language model writes it up under [a fixed set of rules](src/prompt2traffic/data/constitution.md).
This text is checked as well, and it is sent back if it leaves out something visible or mentions something that is not in
the scene.

Cosmos3 then receives the sketch and the text. Positions and timing come from the sketch, while the text sets the colors
and the weather.

![Sketches and the videos made from them](docs/figures/results.png)

*Sketches on top, with the same moments from the finished videos below.*

## Part B: the sketching software

A sketch is a video of colored boxes and lines on a black background. NVIDIA calls it a World Scenario Map, and Cosmos3
was trained to follow it. Prompt2Traffic draws its own in Python, with the same colors, line widths and shading as NVIDIA's
renderer. There is no simulator behind it, which means you are not limited to the roads in someone else's map.

![How a sketch is made](docs/figures/sketching.png)

**(a) Scene.** A road is a list of pieces, and each piece has a length, a turn and a climb. The turns give the curvature
$`\kappa(s)`$ at distance $`s`$ along the road. Its integral is the heading, $`\psi(s)=\int_0^s \kappa(u)\,du`$, and the
middle line of the road is $`\mathbf{c}(s)=\int_0^s (\cos\psi(u),\ \sin\psi(u),\ z'(u))\,du`$. A car at distance
$`s_i`$ along the road and $`d_i`$ to the left of the middle line is at
$`\mathbf{p}_i(t)=\mathbf{c}(s_i(t))+d_i(t)\,\mathbf{n}(s_i(t))`$, where $`\mathbf{n}`$ points left. Since $`d_i`$ is
measured from the road itself, a car keeps its lane through a bend.

**(b) Motion.** A car that changes speed or lane follows the curve $`\sigma(u)=10u^3-15u^4+6u^5`$, so its speed and
acceleration never jump.

**(c) Lens.** Every point is projected through the real lens of the camera. A 120 degree car camera bends straight lines,
and a pinhole model would put anything near the edge of the picture in the wrong place. The seven ordinary car cameras
that Cosmos3 knows are included, and you can describe your own. The four fisheye cameras are not supported yet.

**(d) Drawing.** Lines are drawn before boxes, and far boxes before near ones. The frames are split over several
processes to save time.

## Install

You need Python 3.11 or newer, and a key from [build.nvidia.com](https://build.nvidia.com) if you want videos.

```bash
pip install .
prompt2traffic init      # writes the settings file, prompt2traffic.toml
export NVIDIA_API_KEY=…
prompt2traffic check
```

Every command except `init` reads the settings file. It looks at `--config FILE` first, then at `$PROMPT2TRAFFIC_CONFIG`,
`./prompt2traffic.toml` and `~/.config/prompt2traffic/prompt2traffic.toml`. The file holds the address of each model and the
name of the variable or file that stores your key. Never write the key itself in the settings.

Sketches need neither a key nor a model, so you can try one right after `init`:

```bash
mkdir -p runs/deer && cp examples/deer-on-a-hill-road.json runs/deer/scene.json
prompt2traffic sketch runs/deer
```

## Where the models run

| Section in the settings | Model | Where |
| --- | --- | --- |
| `[writer]` | Qwen4 35B, or any language model with the OpenAI chat format | NVIDIA's servers |
| `[video.nvidia]`, the default | [Cosmos3-Nano](https://build.nvidia.com/nvidia/cosmos3-nano) | NVIDIA's servers |
| `[video.sim-auto]` | [Cosmos3-Nano-Sim-Auto](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto), the fast driving model | a server you start |
| `[video.transfer-auto]` | [Cosmos3-Nano-Transfer-Auto](https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto), the slower driving model | a server you start |

Pick a video model with `--model sim-auto`. Whichever server you pick receives your sketch and the written description, and
the language model's server receives your sentence.

### NVIDIA's servers

NVIDIA offers this as a trial, with its own terms and limits. It screens what you send and puts an invisible SynthID
watermark in the videos. You get ten frames a second from one camera at a time, and you cannot set a seed. NVIDIA does not
host the two driving models, so you have to run those yourself.

### Your own server

These are NVIDIA's commands for a Linux machine with Docker and an NVIDIA GPU. Sim-Auto used about 31 GB of GPU memory in
my runs, and Transfer-Auto about 43 GB with two cameras.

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

`--no-guardrails` turns off the server's safety filters, as NVIDIA's own examples do. Leave it out to keep them. NVIDIA's
Cosmos3 NIM can serve Transfer-Auto too, if you start it with `NIM_MODEL_VARIANT=multiview` and set `api = "nim"`.

### Your own program

To use a different video model, give a command in place of `url`:

```toml
[video.mine]
command = ["./my_program.sh", "{job}", "{result}"]
```

Your program reads the folder `{job}`. The file `job.json` in it holds `frames`, `fps`, `size`, `seed` and a list of
`cameras`. Each camera has a `name`, the `identity` Cosmos3 knows it by, a `prompt` and a `sketch`, which is an MP4 in the
same folder. It has a `picture` too if you asked for a starting picture. Write one `NAME.mp4` per camera into `{result}`
and exit with 0.

## Commands

| Command | What it does |
| --- | --- |
| `make "SENTENCE"` | runs everything, from sentence to video |
| `new "SENTENCE"` | writes the scene and draws the sketch, so you can check them before you pay for a video |
| `edit FOLDER "make the taxi closer"` | changes a scene in words |
| `sketch FOLDER` | draws the sketch again after you edit `scene.json` yourself |
| `video FOLDER` | makes the video, with `--model NAME`, `--seed 2` or `--start PICTURE` if you want them |
| `picture FOLDER` | renders a plain starting picture, if you have [Blender](https://www.blender.org) 5.1 |

Each scene gets its own folder with `scene.json`, `sketch.mp4`, `prompts.json` and the videos. You can edit both JSON files
by hand. The description is only written again when the scene changes.

I would leave out the starting picture. In all three test scenes the video looked more real without one, because Cosmos3
copies the plain look of a rendered picture.

## What a scene can hold

Distances are in meters along the road, measured from where our car starts. Lanes are counted from the middle of the road.
Lanes 1, 2 and up go our way, and lanes -1, -2 and down come toward us. [`form.py`](src/prompt2traffic/form.py) lists
every field.

A road can have bends, hills, a median, crosswalks, stop lines, signs, street lamps and traffic lights that change on a
schedule. For traffic you can use cars, vans, trucks, buses, bikes, people, animals and loose objects, and tell them to
park, change lanes or cross the road.

Use another camera by name with `--camera camera_rear_tele_30fov`, or describe one:

```bash
prompt2traffic sketch runs/deer --camera '{"name": "side", "yaw_deg": 60, "fov_deg": 90, "up_m": 1.5}'
```

Cosmos3 was trained only on its own set of car cameras, so expect worse videos from any other view.

## Status

| Part | Tested so far |
| --- | --- |
| Sketches | Compared with NVIDIA's renderer on three scenes. In the two scenes where Cosmos3 was given both kinds, it followed them equally well. |
| Sim-Auto | Made videos of three scenes through NVIDIA's own Python framework, connected as a `command`. |
| NVIDIA's hosted Cosmos3-Nano | The requests pass NVIDIA's published check. No video has been made with a real key yet. |
| Standard server (vLLM-Omni) | The requests follow NVIDIA's examples. Not tried with a running server yet. |
| NIM | The requests pass NVIDIA's published check. Not tried with a running server yet. |
| Sentence to scene | Tested only with a stand-in for the language model. |

Cars cannot turn at junctions yet, and there are no roundabouts. Colors and light are less reliable than positions. The bus
in the taxi scene is supposed to be red and came out white in every video, and the sunny deer scene came out too dark. A
vehicle that leaves the picture can also come back looking different.

## Development

```bash
python -m unittest discover -s tests     # needs no GPU or network
sh docs/figures/build.sh                 # redraws the figures with LaTeX
```

## License

Apache 2.0, see [LICENSE](LICENSE). The camera calibration and the negative prompt come from NVIDIA under the OpenMDW 1.1
license, and the look of the sketch follows NVIDIA's renderer. [NOTICE](NOTICE) lists the files. The Cosmos3 models are not
included and have their own licenses.
