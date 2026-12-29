"""FastAPI/WebSocket ASGI entrypoint for serving VeriRead via OpenEnv.

Launch locally:
    pip install -e ".[openenv]"
    VERIREAD_DATASET=visheratin/veriread VERIREAD_SPLIT=test \\
        uvicorn veriread_openenv.server.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os

from veriread.adapters.openenv_adapter import VeriReadOpenEnv, create_openenv_app

_max_envs_raw = os.environ.get("VERIREAD_MAX_CONCURRENT_ENVS", "").strip()
_max_envs = int(_max_envs_raw) if _max_envs_raw else None

app = create_openenv_app(VeriReadOpenEnv, max_concurrent_envs=_max_envs)


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
