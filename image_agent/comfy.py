"""Submit image workflows to an already-running loopback ComfyUI server."""

import asyncio
from io import BytesIO
from typing import Any
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx2 as httpx
from PIL import Image, ImageOps

from .workflows import make_workflow


def loopback_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("--comfy-url must be a loopback HTTP(S) origin, such as http://127.0.0.1:8188")
    if parsed.port == 0:
        raise ValueError("--comfy-url must use a nonzero port")
    return url.rstrip("/")


def read_object(response: httpx.Response) -> dict[str, Any]:
    try:
        value = response.json()
    except ValueError as error:
        raise RuntimeError("ComfyUI returned a response that was not JSON") from error
    if not isinstance(value, dict):
        raise RuntimeError("ComfyUI returned an unexpected JSON response")
    return value


def output_image(record: dict[str, Any]) -> dict[str, str]:
    status = record.get("status", {})
    if status.get("status_str") == "error":
        for event in reversed(status.get("messages", [])):
            if (isinstance(event, list) and len(event) == 2
                    and event[0] == "execution_error" and isinstance(event[1], dict)):
                detail = event[1].get("exception_message") or event[1].get("node_type") or "unknown error"
                raise RuntimeError(f"ComfyUI workflow failed: {str(detail)[:450]}")
        raise RuntimeError("ComfyUI workflow failed. Check the ComfyUI console for model or node errors.")
    for output in record.get("outputs", {}).values():
        for entry in output.get("images", []):
            if entry.get("type", "output") == "output" and entry.get("filename"):
                return {"filename": entry["filename"], "subfolder": entry.get("subfolder", ""), "type": "output"}
    raise RuntimeError("ComfyUI finished without returning an output image")


class ComfyBackend:
    def __init__(self, url: str, timeout: float) -> None:
        self.url = loopback_url(url)
        self.timeout = timeout

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.url, timeout=timeout, trust_env=False, follow_redirects=False)

    async def status(self) -> dict[str, Any]:
        try:
            async with self._client(min(self.timeout, 3.0)) as client:
                response = await client.get("/system_stats")
                response.raise_for_status()
                data = read_object(response)
            devices = data.get("devices")
            if not isinstance(data.get("system"), dict) or not isinstance(devices, list):
                raise RuntimeError("The local HTTP service did not identify itself as ComfyUI")
        except (httpx.HTTPError, RuntimeError):
            return {"available": False, "detail": f"Cannot reach ComfyUI at {self.url}. Start it and retry."}
        return {"available": True, "devices": [d.get("name") for d in devices if isinstance(d, dict)]}

    async def render(
        self, operation: str, prompt: str, seed: int, source: Image.Image | None, strength: float
    ) -> Image.Image:
        job_id = uuid4().hex
        try:
            async with asyncio.timeout(self.timeout), self._client(min(self.timeout, 30.0)) as client:
                size = (1024, 1024)
                upload = None
                if source is not None:
                    scale = min(1.0, 1024 / max(source.size))
                    width, height = (max(512, round(edge * scale / 64) * 64) for edge in source.size)
                    size = (width, height)
                    fitted = ImageOps.pad(source, size, method=Image.Resampling.LANCZOS, color="white")
                    upload = await self._upload(client, fitted, job_id)

                graph = make_workflow(operation, prompt, size, seed, f"image-agent/{job_id}",
                                      upload=upload, strength=strength)
                response = await client.post("/prompt", json={"client_id": job_id, "prompt": graph})
                if response.status_code == 400:
                    problem = read_object(response).get("error", {})
                    detail = problem.get("message") if isinstance(problem, dict) else str(problem)
                    raise RuntimeError(f"ComfyUI rejected the workflow: {detail or 'check the models and workflow nodes'}")
                response.raise_for_status()
                prompt_id = read_object(response).get("prompt_id")
                if not isinstance(prompt_id, str) or not prompt_id:
                    raise RuntimeError("ComfyUI did not accept the workflow or return a prompt ID")
                return await self._download_when_ready(client, prompt_id)
        except (TimeoutError, httpx.TimeoutException) as error:
            raise RuntimeError(f"ComfyUI request timed out. The submitted job may still be running at {self.url}.") from error
        except httpx.ConnectError as error:
            raise RuntimeError(f"Cannot reach ComfyUI at {self.url}. Start it and retry.") from error
        except httpx.HTTPStatusError as error:
            raise RuntimeError(f"ComfyUI returned HTTP {error.response.status_code} for {error.request.url.path}.") from error
        except httpx.RequestError as error:
            raise RuntimeError(f"Could not communicate with ComfyUI at {self.url}: {error}") from error

    async def _upload(self, client: httpx.AsyncClient, source: Image.Image, job_id: str) -> str:
        buffer = BytesIO()
        source.save(buffer, format="PNG")
        response = await client.post(
            "/upload/image",
            data={"type": "input", "subfolder": "image-agent"},
            files={"image": (f"{job_id}.png", buffer.getvalue(), "image/png")},
        )
        response.raise_for_status()
        uploaded = read_object(response)
        name = uploaded.get("name")
        folder = uploaded.get("subfolder", "")
        if not isinstance(name, str) or not name or not isinstance(folder, str):
            raise RuntimeError("ComfyUI did not return a path for the uploaded image")
        return f"{folder}/{name}" if folder else name

    async def _download_when_ready(self, client: httpx.AsyncClient, prompt_id: str) -> Image.Image:
        history_path = "/history/" + quote(prompt_id, safe="")
        while True:
            response = await client.get(history_path)
            response.raise_for_status()
            record = read_object(response).get(prompt_id)
            if isinstance(record, dict):
                break
            if record is not None:
                raise RuntimeError("ComfyUI returned an unexpected job history record")
            await asyncio.sleep(0.25)
        response = await client.get("/view", params=output_image(record))
        response.raise_for_status()
        try:
            with Image.open(BytesIO(response.content)) as image:
                return image.convert("RGB")
        except (OSError, Image.DecompressionBombError) as error:
            raise RuntimeError("ComfyUI returned a file that could not be opened as an image") from error
