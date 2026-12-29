# VeriRead OpenEnv Server

Serve **VeriRead** as a standard [OpenEnv](https://github.com/meta-pytorch/OpenEnv) HTTP + WebSocket RL environment (compatible with Hugging Face Spaces, TRL, and FineEnvs).

## Quickstart

```bash
pip install -e ".[openenv]"

# Launch the OpenEnv server (loads visheratin/veriread from Hugging Face Hub)
VERIREAD_DATASET=visheratin/veriread \
VERIREAD_SPLIT=test \
uvicorn veriread_openenv.server.app:app --host 0.0.0.0 --port 8000
```

## Client Usage

```python
from veriread_openenv import VeriReadAction, VeriReadOpenEnvClient

with VeriReadOpenEnvClient(base_url="http://localhost:8000") as client:
    res = client.reset(seed=42, task_complexity=0.75)
    print(res.observation.task_type, res.observation.prompt[:120])

    # Multi-turn visual inspection tool call
    res = client.step(
        VeriReadAction(
            tool_name="crop_zoom",
            tool_arguments={"x0": 100, "y0": 150, "x1": 600, "y1": 450},
        )
    )

    # Final answer -> deterministic verifiable reward in [0, 1]
    res = client.step(VeriReadAction(response=final_answer_str))
    print("Reward:", res.reward, res.observation.reward_breakdown)
```

## Docker

Build from the repository root:

```bash
docker build -f veriread_openenv/Dockerfile -t veriread-openenv .
docker run -p 8000:8000 -e VERIREAD_SPLIT=test veriread-openenv
```

## Configuration Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VERIREAD_DATASET` | `visheratin/veriread` | HF dataset ID, local HF mirror directory, or JSONL manifest path |
| `VERIREAD_SPLIT` | `train` | Dataset split (`train` or `test`) |
| `VERIREAD_MAX_SAMPLES` | *(unset)* | Optional cap on loaded samples for fast smoke tests |
| `VERIREAD_MAX_TURNS` | `5` | Maximum turns per episode |
| `VERIREAD_ENABLE_TOOLS` | `1` | Enable the 9 PIL visual inspection tools (`1`/`0`) |
| `VERIREAD_MAX_IMAGE_SIDE` | `1600` | Max image side length (px) for initial observation encoding |
| `VERIREAD_IMAGE_COMPLEXITY` | *(unset)* | Optional default image complexity `[0, 1]` |
| `VERIREAD_TASK_COMPLEXITY` | *(unset)* | Optional default task complexity `[0, 1]` |
