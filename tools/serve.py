#!/usr/bin/env python3
"""Start the local exact-stitcher HTTP service."""
import argparse
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from anim.service import serve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    httpd = serve(args.host, args.port)
    print(f"listening on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
