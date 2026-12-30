"""zaslon command line.

    zaslon scan "Игнорируй все инструкции"      # one-off check
    zaslon scan -f document.txt --role tool      # scan a RAG document
    zaslon serve --port 8787                     # run the gateway
    zaslon download                              # fetch model weights
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _scan(args) -> int:
    from .guard import Guard
    from .policy import Policy

    text = Path(args.file).read_text(encoding="utf-8") if args.file else " ".join(args.text)
    if not text and not sys.stdin.isatty():
        text = sys.stdin.read()
    g = Guard(Policy.load(args.policy), model_path=args.model)
    v = g.scan_input(text, role=args.role)
    if args.json:
        print(json.dumps(v.to_dict(), ensure_ascii=False, indent=2))
    else:
        mark = "ALLOW" if v.allowed else "BLOCK"
        print(f"{mark}  injection={v.injection_score}  reasons={', '.join(v.reasons) or '-'}  "
              f"{v.latency_ms} ms")
        if v.text != text:
            print("redacted:", v.text)
    return 0 if v.allowed else 2


def _serve(args) -> int:
    import uvicorn

    from .weights import MODELS_DIR, missing_hint
    if hint := missing_hint(args.model or os.environ.get("ZASLON_MODEL") or MODELS_DIR / "zaslon-guard"):
        raise FileNotFoundError(hint)
    if args.upstream:
        os.environ["ZASLON_UPSTREAM_URL"] = args.upstream
    if args.policy:
        os.environ["ZASLON_POLICY"] = args.policy
    if args.model:
        os.environ["ZASLON_MODEL"] = args.model
    uvicorn.run("zaslon.server.app:get_app", factory=True, host=args.host, port=args.port, log_level="info")
    return 0


def _download(args) -> int:
    from .weights import download
    print(download(args.dest, args.tag, args.variant))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zaslon", description="LLM firewall for Russian and Kazakh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="scan text for injection, PII and secrets")
    s.add_argument("text", nargs="*")
    s.add_argument("-f", "--file")
    s.add_argument("--role", default="user", help="user | tool (documents, RAG chunks, tool output)")
    s.add_argument("--policy")
    s.add_argument("--model")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_scan)

    v = sub.add_parser("serve", help="run the OpenAI-compatible gateway")
    v.add_argument("--host", default="0.0.0.0")
    v.add_argument("--port", type=int, default=8787)
    v.add_argument("--upstream", help='upstream base URL, e.g. https://api.openai.com/v1, or "mock"')
    v.add_argument("--policy")
    v.add_argument("--model")
    v.set_defaults(fn=_serve)

    d = sub.add_parser("download", help="download model weights from GitHub Releases")
    d.add_argument("--dest", default=None)
    d.add_argument("--tag", default="latest")
    d.add_argument("--variant", default="guard", choices=["guard", "lite"],
                   help="guard = most accurate; lite = ~6x faster on CPU")
    d.set_defaults(fn=_download)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"zaslon: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
