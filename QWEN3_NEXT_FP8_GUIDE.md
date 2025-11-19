# Qwen3-Next-80B-A3B-Instruct-FP8 on SGLang (Blackwell, CUDA 13.0)

This notes how to serve the FP8 checkpoint on 4× Blackwell GPUs with sglang, plus quick tests and an OpenAI-compatible endpoint sample.

## Prereqs
- CUDA 13.0 toolchain; `nvcc` on `$PATH`.
- 4 GPUs (Blackwell sm120) with ~98 GB each.
- Virtualenv already at `.venv` with: `torch>=2.9.1+cu130`, `sglang>=0.5.5.post3` (editable), rebuilt `sgl-kernel` for sm120, and the model snapshot downloaded (`Qwen/Qwen3-Next-80B-A3B-Instruct-FP8` in HF cache).

## Run the server
Use the bundled script (tuned for Blackwell):

```bash
./run_qwen3_next_server.sh
```

Key flags: tensor-parallel 4, triton attention backend (required on Blackwell for hybrid GDN), DeepGEMM disabled, CUDA graphs disabled, static memory fraction 0.7, CUDA arch list 12.0. Override optional: `PORT`, `CUDA_VISIBLE_DEVICES`, extra `launch_server` args via script trailing args.

## Smoke test (native API)
With the server up on `http://127.0.0.1:30000`:

```bash
./test_qwen3_next.sh
```

It POSTs to `/generate` with a small prompt and prints the returned text; exits non‑zero if parsing fails.

## OpenAI-compatible endpoint
SGLang exposes OpenAI-style routes under `/v1`. Example with the `openai` Python client:

```python
import openai

client = openai.Client(base_url="http://127.0.0.1:30000/v1", api_key="dummy")
resp = client.chat.completions.create(
    model="Qwen/Qwen3-Next-80B-A3B-Instruct-FP8",
    messages=[{"role": "user", "content": "Give me a one-line fact about the Eiffel Tower."}],
    max_tokens=64,
)
print(resp.choices[0].message.content)
```

Or with curl:

```bash
curl -X POST http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
        "model": "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32
      }'
```

## Tips / knobs
- If you want maximum performance later: re-enable DeepGEMM once SM120 recipes land and try removing `--disable-cuda-graph` / lowering `--cuda-graph-max-bs`.
- Missing kernel-config warnings are expected; they fall back to defaults.
- HF cache lives in `~/.cache/huggingface/hub`; ensure enough disk (~82 GB for this model).
