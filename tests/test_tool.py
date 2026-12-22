"""The whole command line, against stand-in servers. No GPU and no network are needed."""

import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from prompt2traffic import cli, config, video

ROOT = Path(__file__).resolve().parents[1]
TAXI = json.loads((ROOT / "examples/taxi-in-the-rain.json").read_text())
PROMPT = (ROOT / "tests/taxi-prompt.txt").read_text()
SHORT = {k: v for k, v in TAXI.items() if k != "cameras"}


class Server(BaseHTTPRequestHandler):
    answers, asked, videos = [], [], []

    def log_message(self, *_):
        pass

    def reply(self, body, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/metadata":
            return self.reply(b'{"model_variant": "multiview"}')
        self.reply(json.dumps({"data": [{"id": "writer"}, {"id": "cosmos"}]}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.endswith("/chat/completions"):
            self.asked.append((json.loads(body), dict(self.headers)))
            answer = self.answers.pop(0)
            return self.reply(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())
        self.videos.append(body)
        if self.path == "/hosted":
            sent = json.loads(body)["transfer"]["wsm"]["video"].split(",")[1]
            return self.reply(json.dumps({"b64_video": sent}).encode())
        if self.path == "/v1/infer":
            views = json.loads(body)["multiview"]["views"]
            made = [dict(camera_key=v["camera_key"], b64_video=v["control"].split(",")[1]) for v in views]
            return self.reply(json.dumps({"multiview": {"videos": made}}).encode())
        # Send the first uploaded sketch back as the "video".
        start = body.index(b"\r\n\r\n", body.index(b'filename="')) + 4
        self.reply(body[start : body.index(b"\r\n--", start)], "video/mp4")


class Tool(unittest.TestCase):
    def setUp(self):
        Server.answers, Server.asked, Server.videos = [], [], []
        self.server = HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name).resolve()
        self.old = os.getcwd()
        os.chdir(self.root)
        self.settings(f'api = "vllm-omni"\nurl = "{self.url}"\nmodel = "cosmos"')

    def tearDown(self):
        os.chdir(self.old)
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()

    def settings(self, fast):
        Path(config.NAME).write_text(
            f'[writer]\nurl = "{self.url}/v1"\nmodel = "writer"\nkey_env = "TEST_KEY"\n[video.fast]\n{fast}\n'
        )

    def run_tool(self, *words):
        out = io.StringIO()
        with (
            patch.object(sys, "argv", ["prompt2traffic", *words]),
            patch.dict(os.environ, {"TEST_KEY": "s3cret"}),
            contextlib.redirect_stdout(out),
            self.assertRaises(SystemExit) as stop,
        ):
            cli.main()
        return stop.exception.code, out.getvalue()

    def test_a_settings_file_is_required(self):
        Path(config.NAME).unlink()
        with patch.object(config, "HOME", self.root / "none"):
            code, _ = self.run_tool("new", "a taxi")
        self.assertIn("prompt2traffic init", code)

    def test_init_writes_settings_that_load_and_never_overwrites(self):
        self.assertEqual(self.run_tool("init", "a.toml")[0], 0)
        self.assertIn("url", config.load("a.toml").video("transfer-auto"))
        self.assertEqual(config.load("a.toml").video()["api"], "nvidia")
        self.assertIn("already exists", self.run_tool("init", "a.toml")[0])

    def test_check_reports_what_works_and_what_does_not(self):
        self.assertEqual(self.run_tool("check")[0], 0)
        self.settings(f'api = "vllm-omni"\nurl = "{self.url}"\nmodel = "other"')
        code, out = self.run_tool("check")
        self.assertEqual(code, 1)
        self.assertIn("not other", out)
        with Path(config.NAME).open("a") as f:
            f.write('[picture]\nblender = "/no/such/blender"\n')
        self.assertIn("no program at /no/such/blender", self.run_tool("check")[1])

    def test_sentence_to_video_with_mistakes_on_the_way(self):
        bad = {**SHORT, "others": [{"name": "c", "kind": "car", "look": "red car", "lane": 2, "ahead_m": 3}]}
        Server.answers = ["no json", json.dumps(bad), json.dumps(SHORT), "Rain.", f"<think>hm</think>{PROMPT}"]
        code, out = self.run_tool("make", "a taxi cuts in", "--out", "taxi")
        self.assertEqual(code, 0, out)
        self.assertIn("touch", Server.asked[2][0]["messages"][-1]["content"])
        self.assertEqual(Server.asked[0][1]["Authorization"], "Bearer s3cret")
        self.assertEqual(json.loads(Path("taxi/scene.json").read_text())["cameras"], ["camera_front_wide_120fov"])
        size, frames = video.read("taxi/video-fast-1.mp4")
        self.assertEqual(sum(1 for _ in frames), 301)
        self.assertIn(b"control_reference_index", Server.videos[0])
        self.assertNotIn(b"vision_reference_index", Server.videos[0])
        # The text is kept for the next video, and written again once the scene has changed.
        self.assertEqual(self.run_tool("video", "taxi", "--seed", "2")[0], 0)
        self.assertEqual(len(Server.asked), 5)
        Server.answers = [json.dumps({**SHORT, "title": "changed"}), PROMPT]
        self.assertEqual(self.run_tool("edit", "taxi", "slower")[0], 0)
        self.assertEqual(self.run_tool("video", "taxi", "--seed", "3")[0], 0)
        self.assertEqual(len(Server.asked), 7)

    def scene_folder(self):
        Path("s").mkdir()
        Path("s/scene.json").write_text(json.dumps(TAXI))
        Server.answers = [PROMPT]

    def test_the_slow_model_gets_a_negative_prompt_and_its_own_length(self):
        self.settings(
            f'api = "vllm-omni"\nurl = "{self.url}"\nmodel = "cosmos"\nsteps = 35\nguidance = 3\nshift = 10\nmax_frames = 99'
        )
        self.scene_folder()
        self.assertEqual(self.run_tool("video", "s")[0], 0)
        for words in (b"per_view_negative_prompt", b'name="flow_shift"\r\n\r\n10', b'name="num_frames"\r\n\r\n97\r\n'):
            self.assertIn(words, Server.videos[0])
        self.assertEqual(sum(1 for _ in video.read("s/video-fast-1.mp4")[1]), 97)

    def test_nvidias_hosted_server_gets_ten_frames_a_second(self):
        self.settings(f'api = "nvidia"\nurl = "{self.url}/hosted"\nmodel = "x"\nkey_env = "TEST_KEY"')
        self.assertEqual(self.run_tool("check")[0], 0)
        self.scene_folder()
        self.assertEqual(self.run_tool("video", "s")[0], 0)
        body = json.loads(Server.videos[0])
        self.assertEqual((body["num_frames"], body["fps"], body["model_mode"]), (101, 10, "video2video"))
        self.assertNotIn("seed", body)
        self.assertNotIn("s3cret", json.dumps(body))
        self.assertIn("cannot start", self.run_tool("video", "s", "--start", "s/scene.json")[0])
        keep = os.environ.get("PROMPT2TRAFFIC_KEEP_HOSTED")
        if keep:
            Path(keep).write_bytes(Server.videos[0])

    def test_nvidias_nim_gets_its_own_kind_of_request(self):
        self.settings(f'url = "{self.url}"\nmodel = "cosmos"\napi = "nim"\nmax_frames = 97')
        self.assertEqual(self.run_tool("check")[0], 0)
        self.scene_folder()
        self.assertEqual(self.run_tool("video", "s")[0], 0)
        body = json.loads(Server.videos[0])
        self.assertEqual((body["model_mode"], body["num_frames"]), ("text2video", 97))
        self.assertTrue(body["multiview"]["per_view_negative_prompt"])
        Path("sent.mp4").write_bytes(base64.b64decode(body["multiview"]["views"][0]["control"].split(",")[1]))
        self.assertEqual(sum(1 for _ in video.read("sent.mp4")[1]), 100)
        keep = os.environ.get("PROMPT2TRAFFIC_KEEP_REQUEST")
        if keep:
            Path(keep).write_bytes(Server.videos[0])

    def test_your_own_program_can_make_the_video(self):
        script = self.root / "mine.py"
        script.write_text(
            "import json, shutil, sys\njob, out = sys.argv[1:]\nplan = json.load(open(job + '/job.json'))\n"
            "assert plan['frames'] == 97 and plan['cameras'][0]['prompt']\n"
            "for c in plan['cameras']: shutil.copy(job + '/' + c['sketch'], out + '/' + c['name'] + '.mp4')\n"
        )
        self.settings(f'command = ["{sys.executable}", "{script}", "{{job}}", "{{result}}"]\nmax_frames = 100')
        self.scene_folder()
        code, out = self.run_tool("video", "s")
        self.assertEqual(code, 0, out)
        self.assertTrue(Path("s/video-fast-1.mp4").is_file())

    def test_failures_are_one_clear_line(self):
        Server.answers = ["no"] * 6
        self.assertIn("6 tries", self.run_tool("new", "x")[0])
        self.assertFalse(Path("runs").exists())
        self.settings('api = "vllm-omni"\nurl = "http://127.0.0.1:9"\nmodel = "cosmos"')
        self.scene_folder()
        self.assertIn("No answer from the video server", self.run_tool("video", "s")[0])
        self.settings('api = "nim"\nurl = "http://x"\nmodel = "cosmos"\nurll = 1')
        self.assertIn("urll", self.run_tool("video", "s")[0])


if __name__ == "__main__":
    unittest.main()
