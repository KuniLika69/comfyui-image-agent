from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread

from PIL import Image
import pytest

from image_agent.agent import RoutingError, model_endpoint, route


@contextmanager
def model_stub(tool_calls):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            response = json.dumps({"choices": [{"message": {"tool_calls": tool_calls}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join(timeout=2)


def tool_call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_agent_hands_its_own_source_path_to_the_mcp_server(tmp_path):
    source = tmp_path / "source with spaces.png"
    Image.new("RGB", (32, 17), "pink").save(source)
    output_dir = tmp_path / "images"
    prompt = "Keep the foreground and change the background to a night city."

    with model_stub([tool_call("edit_image", {"prompt": prompt})]) as (url, requests):
        process = subprocess.run(
            [sys.executable, "-m", "image_agent.agent", prompt, "--mode", "demo",
             "--model-url", url, "--model", "test-model", "--image", str(source),
             "--output-dir", str(output_dir)],
            capture_output=True, encoding="utf-8", timeout=30,
        )

    assert process.returncode == 0, process.stderr
    response = json.loads(process.stdout)
    assert response["routing"] == "local_model"
    assert response["tool"] == "edit_image"
    assert response["arguments"]["image"] == str(source.resolve())
    result = Path(response["result"]["image_path"])
    assert result.exists() and result.resolve().parent == output_dir.resolve()

    assert len(requests) == 1
    path, request = requests[0]
    assert path == "/v1/chat/completions"
    assert request["model"] == "test-model"
    assert request["messages"][-1]["content"].startswith("Input image supplied: yes\n")
    edit = next(tool["function"] for tool in request["tools"] if tool["function"]["name"] == "edit_image")
    assert "image" not in edit["parameters"]["properties"]
    assert source.name not in json.dumps(request)


@pytest.mark.parametrize(("calls", "message"), [
    ([], "received 0"),
    ([tool_call("edit_image", {"prompt": "Blue"})] * 2, "received 2"),
    ([tool_call("other_tool", {})], "unavailable tool"),
    ([tool_call("edit_image", {"prompt": "Blue", "image": "unexpected.png"})], "unexpected"),
])
def test_model_cannot_select_an_undeclared_command_or_argument(calls, message):
    declared_tools = [{
        "type": "function",
        "function": {
            "name": "edit_image",
            "parameters": {"properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
        },
    }]
    with model_stub(calls) as (url, _):
        with pytest.raises(RoutingError, match=message):
            route(url, "test-model", "Make it blue", declared_tools, has_image=True, timeout=2)


def test_agent_rejects_remote_model_endpoints():
    with pytest.raises(RoutingError, match="loopback"):
        model_endpoint("https://example.com/v1")
