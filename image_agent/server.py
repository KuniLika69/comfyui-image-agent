"""Four MCP tools, with selectable demo and ComfyUI backends."""

from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from PIL import Image, ImageOps

from . import demo
from .comfy import ComfyBackend

IMAGE_ANNOTATIONS = {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False}


def load_source(path: str) -> Image.Image:
    source = Path(path).expanduser()
    if not source.is_file():
        raise ToolError("Supply an existing local file as the input image")
    try:
        with Image.open(source) as opened:
            if opened.width * opened.height > 25_000_000:
                raise ToolError("Source image must be at most 25 megapixels")
            rgba = ImageOps.exif_transpose(opened).convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            background.alpha_composite(rgba)
            return background.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ToolError("Could not open the source image. Use a readable PNG or JPEG file.") from error


def save_result(image: Image.Image, directory: Path, operation: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{operation}-{uuid4().hex[:16]}.png"
    temporary = target.with_suffix(".tmp")
    try:
        image.save(temporary, format="PNG")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def create_server(mode: str, output_dir: Path, comfy_url: str, timeout: float) -> FastMCP:
    output_dir = output_dir.expanduser().resolve()
    backend = ComfyBackend(comfy_url, timeout) if mode == "comfyui" else None
    server = FastMCP(
        "Local ComfyUI Image Agent",
        instructions=("Use generate_image to create a new image, image_to_image to restyle or redraw an "
                      "existing image, and edit_image for a targeted edit such as replacing a background. "
                      "For edits, only pass a local file specified by the user or returned by an earlier tool. "
                      "Use image_status to check availability. Return the saved image path. Demo outputs are "
                      "procedural fixtures, visually separate from image model results."),
    )

    async def render(
        operation: str, prompt: str, seed: int, image_path: str | None = None, strength: float = 0.45
    ) -> dict[str, Any]:
        prompt = prompt.strip()
        if not 3 <= len(prompt) <= 8_000:
            raise ToolError("Provide a descriptive prompt of 3 to 8,000 characters")
        if not 0 <= seed < 2**63:
            raise ToolError("Seed must be a nonnegative integer below 2^63")
        if not 0.05 <= strength <= 1.0:
            raise ToolError("Strength must be between 0.05 and 1.0")

        started = time.monotonic()
        source = load_source(image_path) if image_path is not None else None
        try:
            if backend is not None:
                result = await backend.render(operation, prompt, seed, source, strength)
            elif source is None:
                result = demo.landscape(prompt, seed)
            else:
                result = demo.transform(source, operation, strength)
            path = save_result(result, output_dir, operation)
        except (OSError, RuntimeError, ValueError) as error:
            raise ToolError(str(error)) from error
        return {"mode": mode, "operation": operation, "image_path": str(path), "seed": seed,
                "width": result.width, "height": result.height, "simulated": backend is None,
                "elapsed_seconds": round(time.monotonic() - started, 4)}

    @server.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def image_status() -> dict[str, Any]:
        """Check if the image backend is available without loading a model or creating an image."""
        status = await backend.status() if backend is not None else {"available": True}
        return {"mode": mode, "simulated": backend is None, **status}

    @server.tool(annotations=IMAGE_ANNOTATIONS)
    async def generate_image(prompt: str, seed: int = 42) -> dict[str, Any]:
        """Create a new image from a text prompt. Use when the request has no existing image to modify."""
        return await render("generate_image", prompt, seed)

    @server.tool(annotations=IMAGE_ANNOTATIONS)
    async def image_to_image(prompt: str, image: str, strength: float = 0.45, seed: int = 42) -> dict[str, Any]:
        """Restyle or redraw the full existing local image. Strength controls the size of the change."""
        return await render("image_to_image", prompt, seed, image, strength)

    @server.tool(annotations=IMAGE_ANNOTATIONS)
    async def edit_image(prompt: str, image: str, seed: int = 42) -> dict[str, Any]:
        """Make a targeted change to an existing local image, such as replacing its background or an object."""
        return await render("edit_image", prompt, seed, image)

    return server
