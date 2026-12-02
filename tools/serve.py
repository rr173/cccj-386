#!/usr/bin/env python3
"""Start the local exact-stitcher + distribution service."""
import argparse
import os
import sys

ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, ROOT)

from anim.service import serve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--state",
        default=os.environ.get("DISTRIBUTION_STATE",
                                os.path.join(ROOT, "var",
                                            "distribution-state.json")),
        help="JSON file for persisted distribution state; pass an empty "
             "string for in-memory state only")
    args = ap.parse_args()
    state_path = args.state or None
    httpd = serve(args.host, args.port, state_path)
    print(f"listening on http://{args.host}:{args.port} "
          f"(state={state_path or 'in-memory'})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
