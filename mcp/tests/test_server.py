#!/usr/bin/env python3
"""robodb_mcp: the MCP server's tools, called by an MCP client, against a stand-in RoboDB. No network.

    uvx --from . python tests/test_server.py            (in the folder above this one)

Needs the `mcp` package. Where it is missing the tests are skipped, unless ROBODB_NEED_MCP=1 (as in the GitHub job).
"""
import asyncio
import base64
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[2] / "python")]
try:
    import mcp
    import robodb_mcp
except ImportError as e:
    if os.environ.get("ROBODB_NEED_MCP") or (getattr(e, "name", None) or "").split(".")[0] not in ("mcp", "mcp_types", "pydantic"):
        raise
    mcp = None

ID = "ep_" + "0" * 28
JPEG = b"\xff\xd8\xffjpeg"


class StandIn(BaseHTTPRequestHandler):
    seen, plan, steps = [], [], 300

    def answer(self, status, data):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(status); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def handle_any(self):
        cls = type(self)
        n = int(self.headers.get("Content-Length") or 0)
        cls.seen.append((self.path, json.loads(self.rfile.read(n)) if n else None, self.headers.get("User-Agent")))
        if cls.plan:
            return self.answer(*cls.plan.pop(0))
        if self.path == "/api/v1/examples/search":
            return self.answer(200, dict(examples=[dict(rank=1, id=ID, task="pick\nup " * 3000, robot="so101", robot_name="SO-101 family", duration_s=30.0,
                                                        frames=dict(first="https://r/1", last="https://r/2"), clip=None, dataset="Community dataset")],
                                         effort=dict(asked="medium", used="low"), usage=dict(searches_used=4, search_limit=10)))
        if self.path.endswith("/first"):
            return self.answer(200, JPEG)
        if self.path.startswith("/api/v1/frames/"):
            return self.answer(404, dict(error=dict(type="not_found", message="No such picture or clip.")))
        if "/actions" in self.path:
            return self.answer(200, dict(id=ID, fps=10, rate=10, robot_type="so_follower", steps=cls.steps, timestamp=[k / 10 for k in range(cls.steps)],
                                         columns={"action": dict(names=["pan"], values=[[k] for k in range(cls.steps)]),
                                                  "observation.state": dict(names=["pan"], values=[[k] for k in range(cls.steps)])}))
        if self.path == "/api/v1/robots":
            return self.answer(200, dict(robots=[dict(id="so101", name="SO-101 family")]))
        return self.answer(200, dict(searches_used=4, search_limit=None))

    do_GET = do_POST = handle_any

    def log_message(self, *a):
        pass


@unittest.skipUnless(mcp, "the mcp package is not installed")
class Server(unittest.TestCase):
    def setUp(self):
        StandIn.seen, StandIn.plan = [], []
        server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn); server.daemon_threads = True
        threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True).start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        old = {k: os.environ.get(k) for k in ("ROBODB_API_KEY", "ROBODB_BASE_URL")}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.update({k: v}) for k, v in old.items()])
        os.environ.update(ROBODB_API_KEY="rdb_" + "a" * 64, ROBODB_BASE_URL=f"http://127.0.0.1:{server.server_port}")
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def call(self, tool, bad=False, **arguments):
        async def go():
            async with mcp.Client(robodb_mcp.mcp) as c:
                return await c.call_tool(tool, arguments)
        result = asyncio.run(go())
        self.assertEqual(result.is_error, bad, result.content)
        return result.content

    def test_the_tools_and_which_ones_count(self):
        async def go():
            async with mcp.Client(robodb_mcp.mcp) as c:
                return (await c.list_tools()).tools
        tools = {t.name: t for t in asyncio.run(go())}
        self.assertEqual(set(tools), {"search_examples", "get_frames", "get_actions", "save_actions", "list_robots", "get_usage"})
        self.assertIn("COUNTS ONE SEARCH", tools["search_examples"].description)
        self.assertEqual({n for n, t in tools.items() if t.annotations.read_only_hint}, {"get_frames", "get_actions", "list_robots", "get_usage"})

    def test_a_search(self):
        scene = self.folder / "scene.jpg"; scene.write_bytes(JPEG)
        text = self.call("search_examples", task="put it in", image_path=str(scene), robot="so101", arms=1)[0].text
        path, body, agent = StandIn.seen[0]
        self.assertEqual(body, dict(task="put it in", effort="medium", k=3, include_actions=False, include_images=False, robot="so101", arms=1,
                                    image="data:image/jpeg;base64," + base64.b64encode(JPEG).decode()))
        self.assertRegex(agent, r"^robodb-python/\S+ robodb-mcp/\S+$")
        answer = json.loads(text)
        self.assertEqual((answer["examples"][0]["id"], answer["examples"][0]["seconds"]), (ID, 30.0))
        self.assertLess(len(text), 1000, "a caption of thousands of characters is cut")
        self.assertEqual(answer["note"], "4 searches used of 10. This search ran at low effort: RoboDB could not give the effort asked for just now.")

    def test_a_file_that_is_no_picture_is_not_sent(self):
        secret = self.folder / "secret.jpg"; secret.write_text("password")
        self.assertIn("must be a PNG", self.call("search_examples", bad=True, task="x", image_path=str(secret))[0].text)
        self.assertIn("No such file", self.call("search_examples", bad=True, task="x", image_path=str(self.folder / "none.jpg"))[0].text)
        huge = self.folder / "huge.jpg"
        with open(huge, "wb") as f:
            f.write(JPEG); f.truncate(13 * 1024 * 1024)
        for path, word in ((str(huge), "larger than 12 MB"), ("/dev/zero", "No such file"), ("\\\\host\\share\\x.png", "on this computer"),
                           ("/\\host\\share\\x.png", "on this computer"), ("~nobody-here/x.png", "home")):
            self.assertIn(word, self.call("search_examples", bad=True, task="x", image_path=path)[0].text)
        self.assertEqual(StandIn.seen, [])

    def test_frames_are_pictures(self):
        words, picture = self.call("get_frames", example_id=ID)
        self.assertEqual((words.text, picture.type, picture.mime_type, base64.b64decode(picture.data)), ("First picture:", "image", "image/jpeg", JPEG))
        self.call("get_frames", bad=True, example_id="../../etc")

    def test_actions_to_read_and_to_save(self):
        text = self.call("get_actions", example_id=ID, max_steps=3)[0].text
        self.assertIn("3 steps evenly picked from 300", text); self.assertTrue(text.endswith("time_s,pan\n0,0\n15,150\n29.9,299"), text)
        self.assertNotIn("observation.state", text); self.assertIn("observation.state", self.call("get_actions", example_id=ID, include_state=True)[0].text)
        self.assertTrue(StandIn.seen[0][0].endswith("?rate=full"))
        out = self.folder / "demo.json"
        self.assertIn(str(out), self.call("save_actions", example_id=ID, arms=1, path=str(out))[0].text)
        self.assertTrue(StandIn.seen[-1][0].endswith("?rate=full&arms=1"))
        self.assertEqual(len(json.loads(out.read_text())["columns"]["action"]["values"]), 300)

    def test_a_file_is_never_overwritten(self):
        kept = self.folder / "kept.json"; kept.write_text("mine")
        (self.folder / "link.json").symlink_to(self.folder / "elsewhere")
        (self.folder / ".claude").mkdir(); (self.folder / "way").symlink_to(self.folder / ".claude")
        for name in ("kept.json", "link.json", ".bashrc", "none/a.json", ".mcp.json", ".claude/settings.json", "way/settings.json"):
            self.call("save_actions", bad=True, example_id=ID, path=str(self.folder / name))
        self.assertEqual((kept.read_text(), (self.folder / "elsewhere").exists(), StandIn.seen), ("mine", False, []), "refused before anything is fetched")

    def test_half_a_file_is_not_left_behind(self):
        real = open

        def full(file, mode="r", *a, **k):
            f = real(file, mode, *a, **k)
            if mode == "x":
                f.flush = lambda: (_ for _ in ()).throw(OSError(28, "No space left on device"))
            return f
        robodb_mcp.open = full; self.addCleanup(delattr, robodb_mcp, "open")
        self.assertIn("No space", self.call("save_actions", bad=True, example_id=ID, path=str(self.folder / "a.json"))[0].text)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_a_partial_ranking_is_said(self):
        StandIn.plan = [(200, dict(examples=[], effort=dict(asked="high", used="high", partial=True), usage=dict(searches_used=1, search_limit=10)))]
        self.assertIn("ran out of time", self.call("search_examples", task="x")[0].text)

    def test_robots_and_usage(self):
        self.assertEqual(json.loads(self.call("list_robots")[0].text), [dict(id="so101", name="SO-101 family")])
        self.assertEqual(self.call("get_usage")[0].text, "4 searches used, no limit")

    def test_problems_are_told_in_words(self):
        StandIn.plan = [(402, dict(error=dict(type="search_limit_reached", message="You have used your 10 API searches.")))]
        self.assertIn("used your 10", self.call("search_examples", bad=True, task="x")[0].text)
        StandIn.plan = [(503, dict(error=dict(type="unavailable", message="Search failed This search may have been counted.")))]
        self.assertIn("may have been counted", self.call("search_examples", bad=True, task="x")[0].text)
        self.assertEqual(len(StandIn.seen), 2, "and it is not sent again")
        del os.environ["ROBODB_API_KEY"]
        text = self.call("get_usage", bad=True)[0].text
        self.assertIn("ROBODB_API_KEY", text); self.assertIn("do not ask them to paste the key", text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
