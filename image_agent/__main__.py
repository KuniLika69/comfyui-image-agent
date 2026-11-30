import argparse
import math
from pathlib import Path

from .server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local image MCP server over stdio.")
    parser.add_argument("--mode", choices=("demo", "comfyui"), default="demo")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--timeout", type=float, default=600, help="ComfyUI time limit in seconds.")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive, finite number")
    try:
        server = create_server(args.mode, args.output_dir, args.comfy_url, args.timeout)
    except ValueError as error:
        parser.error(str(error))
    server.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
