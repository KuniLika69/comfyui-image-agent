import asyncio
from contextlib import asynccontextmanager
import hashlib
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import sys
from threading import Thread
from urllib.parse import parse_qs, urlsplit

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image
import pytest


TOOLS = {"image_status", "generate_image", "image_to_image", "edit_image"}


@asynccontextmanager
async def connect(output, *, mode="demo", options=()):
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m", "image_agent", "--mode", mode, "--output-dir", str(output), *options
        ],
    )
    async with asyncio.timeout(30):
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


async def call(session, name, arguments=None):
    result = await session.call_tool(name, arguments or {})
    assert not result.is_error, result.content
    assert isinstance(result.structured_content, dict), result
    return result.structured_content


def check_png(result, output, operation, mode):
    assert result["mode"] == mode
    assert result["operation"] == operation
    path = Path(result["image_path"])
    assert path.resolve().parent == output.resolve()
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == (result["width"], result["height"])
        image.verify()
    return path


def test_demo_tools_over_stdio(tmp_path):
    async def run():
        async with connect(tmp_path) as session:
            assert {tool.name for tool in (await session.list_tools()).tools} == TOOLS
            status = await call(session, "image_status")
            assert status["mode"] == "demo"
            assert status["available"] is True

            args = {"prompt": "A brass turtle under a pink sunset", "seed": 23}
            generated = await call(session, "generate_image", args)
            original = check_png(generated, tmp_path, "generate_image", "demo")
            repeated = await call(session, "generate_image", args)
            repeated_path = check_png(repeated, tmp_path, "generate_image", "demo")
            original_bytes = original.read_bytes()
            assert repeated_path != original
            assert repeated_path.read_bytes() == original_bytes

            variants = {
                "image_to_image": {"prompt": "Restyle it like a cyan blueprint", "strength": 0.6},
                "edit_image": {"prompt": "Change the background to a night city"},
            }
            for operation, arguments in variants.items():
                result = await call(session, operation, {**arguments, "image": str(original)})
                variant = check_png(result, tmp_path, operation, "demo")
                assert variant != original
                assert variant.read_bytes() != original_bytes
            assert original.read_bytes() == original_bytes

    asyncio.run(run())


def test_missing_source_returns_a_tool_error(tmp_path):
    async def run():
        async with connect(tmp_path) as session:
            result = await session.call_tool(
                "edit_image", {"image": str(tmp_path / "missing.png"), "prompt": "Make it blue"}
            )
            assert result.is_error
            message = " ".join(getattr(block, "text", "") for block in result.content).lower()
            assert all(word in message for word in ("existing", "image", "file"))
            assert not list(tmp_path.glob("*.png"))

    asyncio.run(run())


@pytest.fixture
def comfy_stub():
    png = io.BytesIO()
    Image.new("RGB", (17, 11), "orange").save(png, format="PNG")
    queued = []
    uploads = []
    views = []
    history = {"ready": True, "queries": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/system_stats":
                self.reply({"system": {}, "devices": [{"name": "CPU test fixture"}]})
            elif url.path.startswith("/history/"):
                history["queries"] += 1
                job_id = url.path.split("/")[-1]
                if history["ready"]:
                    self.reply({
                        job_id: {
                            "status": {"status_str": "success", "completed": True},
                            "outputs": {"save": {"images": [{
                                "filename": "render.png", "subfolder": "test-output", "type": "output"
                            }]}},
                        },
                    })
                else:
                    self.reply({})
            elif url.path == "/view":
                views.append(parse_qs(url.query))
                self.reply(png.getvalue(), content_type="image/png")
            else:
                self.send_error(404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/upload/image":
                uploads.append((self.headers["Content-Type"], body))
                self.reply({"name": "received.png", "subfolder": "image-agent", "type": "input"})
            elif self.path == "/prompt":
                queued.append(json.loads(body))
                self.reply({"prompt_id": f"job-{len(queued)}"})
            else:
                self.send_error(404)

        def reply(self, body, *, content_type="application/json"):
            body = json.dumps(body).encode() if isinstance(body, dict) else body
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", queued, uploads, views, history
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_comfyui_workflows_over_stdio(tmp_path, comfy_stub):
    url, queued, uploads, views, _ = comfy_stub
    output = tmp_path / "results"
    source = tmp_path / "source.png"
    Image.new("RGB", (20, 8), "blue").save(source)
    source_digest = hashlib.sha256(source.read_bytes()).digest()
    base_args = {"prompt": "A brass turtle", "seed": 81}

    async def run():
        async with connect(output, mode="comfyui", options=("--comfy-url", url)) as session:
            status = await call(session, "image_status")
            assert status["mode"] == "comfyui"
            assert status["available"] is True
            operations = {
                "generate_image": base_args,
                "image_to_image": {**base_args, "image": str(source), "strength": 0.61},
                "edit_image": {**base_args, "image": str(source)},
            }
            for operation, arguments in operations.items():
                result = await call(session, operation, arguments)
                check_png(result, output, operation, "comfyui")
                assert (result["width"], result["height"]) == (17, 11)
            return operations

    operations = asyncio.run(run())
    assert len(queued) == len(views) == 3
    for operation, request in zip(operations, queued, strict=True):
        nodes = list(request["prompt"].values())
        assert any(node["inputs"].get("seed") == base_args["seed"] for node in nodes)
        assert any(base_args["prompt"] in node["inputs"].values() for node in nodes)
        assert bool(request["client_id"])
        input_nodes = [node for node in nodes if node["class_type"] == "LoadImage"]
        if operation == "generate_image":
            assert not input_nodes
        else:
            assert len(input_nodes) == 1
            assert input_nodes[0]["inputs"]["image"] == "image-agent/received.png"
        if operation == "image_to_image":
            assert any(node["inputs"].get("denoise") == 0.61 for node in nodes)
        if operation == "edit_image":
            assert any(node["class_type"] == "TextEncodeQwenImageEditPlus" for node in nodes)

    assert len(uploads) == 2
    for content_type, body in uploads:
        assert content_type.startswith("multipart/form-data;")
        assert b'name="subfolder"' in body and b"image-agent" in body
        assert b'name="type"' in body and b"input" in body
        assert b"\x89PNG\r\n\x1a\n" in body
    assert all(view == {
        "filename": ["render.png"], "subfolder": ["test-output"], "type": ["output"]
    } for view in views)
    assert hashlib.sha256(source.read_bytes()).digest() == source_digest


def test_unresponsive_comfyui_job_hits_a_deadline(tmp_path, comfy_stub):
    url, queued, _, views, history = comfy_stub
    history["ready"] = False

    async def run():
        async with connect(tmp_path, mode="comfyui", options=("--comfy-url", url, "--timeout", "1")) as session:
            result = await session.call_tool("generate_image", {"prompt": "A brass turtle"})
            assert result.is_error
            message = " ".join(getattr(block, "text", "") for block in result.content).lower()
            assert "time" in message or "deadline" in message

    asyncio.run(run())
    assert len(queued) == 1
    assert history["queries"] > 0
    assert not views
    assert not list(tmp_path.glob("*.png"))


def test_offline_comfyui_status_and_generation(tmp_path):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}"

        async def run():
            async with connect(tmp_path, mode="comfyui", options=("--comfy-url", endpoint)) as session:
                status = await call(session, "image_status")
                assert status["mode"] == "comfyui"
                assert status["available"] is False
                result = await session.call_tool("generate_image", {"prompt": "A brass turtle"})
                assert result.is_error
                message = " ".join(getattr(block, "text", "") for block in result.content).lower()
                assert "comfyui" in message

        asyncio.run(run())
