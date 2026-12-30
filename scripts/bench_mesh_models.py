#!/usr/bin/env python3
"""Standard model-specific PP2xTP2 benchmark for radiance-mesh.

Writes JSON results under bench/results/<version>/<model>.json and regenerates
bench/results/SUMMARY.md comparing every published version side-by-side.
"""
import argparse
import base64
import concurrent.futures
import http.client
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

GPU_SCOPE = "/mnt/gostar_data/models/radiance-gpu-scope.sh"
GPUS = [
    "GPU-ab75bcc8e27b2c75",
    "GPU-048200e09844fd51",
    "GPU-7f082536d27449f3",
    "GPU-e6d41cf38c92d295",
]

# Model-specific PP2xTP2 benchmark profiles matching the production launchers.
MODELS = {
    "qwen4-iq6r-pp2": {
        "served_name": "qwen4-35b-a3b-iq6r",
        "model": "/mnt/gostar_data/models/qwen4-35b-a3b-work/hf-iq6r/qwen4-35b-a3b-iq6r-long-mtp.rad",
        "args": [
            "--tp", "4", "--pp", "2", "--pp-split", "20,20", "--tp-wire", "exact",
            "--ngram-placement", "ram", "--vision-tower-placement", "vram", "--kv-cache-dtype", "bf16",
            "--max-num-seqs", "32", "--max-model-len", "295000", "--max-num-batched-tokens", "6144",
            "--prefix-cache-mib", "8192", "--prefix-resume", "nearest",
            "--checkpoint-policy", "tip-only", "--checkpoint-slots", "32",
            "--num-speculative-tokens", "3", "--draft-window", "fixed",
            "--draft-depth", "fixed", "--draft-depth-load", "off", "--draft-coupling", "on",
            "--prefill-span", "2", "--prefill-span-pass", "step", "--prefill-span-min", "0",
            "--reasoning-effort-map", "medium=high",
        ],
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [8, 32],
    },
    "qfn-iqr-v4-pp2": {
        "served_name": "qwen3.8-next-flash-iqr-v4",
        "model": "/mnt/gostar_data/models/StillDeadcode/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad",
        "args": [
            "--tp", "4", "--pp", "2", "--pp-split", "25,23", "--tp-wire", "exact",
            "--ngram-placement", "disk", "--vision-tower-placement", "vram", "--kv-cache-dtype", "bf16",
            "--max-num-seqs", "32", "--max-model-len", "262144",
            "--max-num-batched-tokens", "6144", "--prefix-cache-mib", "16384", "--prefix-cache-ttl", "0",
            "--checkpoint-policy", "tip-only", "--checkpoint-interval", "6144", "--checkpoint-slots", "auto",
            "--num-speculative-tokens", "6", "--draft-window", "adaptive", "--draft-coupling", "on",
            "--prefix-resume", "nearest",
        ],
        "optional_args": ["--prefill-room-gate", "on"],
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [8, 32],
    },
    "qfn-iqr-v4-tp4": {
        "served_name": "qwen3.8-next-flash-iqr-v4",
        "model": "/mnt/gostar_data/models/StillDeadcode/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad",
        "gpus": GPUS,
        "args": [
            "--tp", "4", "--tp-wire", "exact",
            "--ngram-placement", "disk", "--vision-tower-placement", "vram", "--kv-cache-dtype", "bf16",
            "--max-num-seqs", "16", "--max-model-len", "262144",
            "--max-num-batched-tokens", "2048", "--prefix-cache-mib", "16384", "--prefix-cache-ttl", "0",
            "--checkpoint-policy", "tip-only", "--checkpoint-interval", "2048", "--checkpoint-slots", "auto",
            "--num-speculative-tokens", "6", "--draft-window", "adaptive", "--draft-coupling", "on",
            "--prefix-resume", "nearest",
        ],
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [4, 8, 16],
    },
    "qfn-iqr-v4-tp2": {
        "served_name": "qwen3.8-next-flash-iqr-v4",
        "model": "/mnt/gostar_data/models/StillDeadcode/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad",
        "gpus": GPUS[:2],
        "args": [
            "--tp", "2", "--tp-wire", "exact", "--p2p", "on",
            "--placement", "expert_tiered", "--weights-disk-tier",
            "--ngram-placement", "disk", "--vision-tower-placement", "vram",
            "--host-pool-mib", "56320", "--kv-cache-dtype", "bf16",
            "--max-num-seqs", "16", "--max-model-len", "262144",
            "--max-num-batched-tokens", "6144", "--prefix-cache-mib", "16384", "--prefix-cache-ttl", "0",
            "--checkpoint-policy", "tip-only", "--checkpoint-interval", "6144", "--checkpoint-slots", "auto",
            "--num-speculative-tokens", "6", "--draft-window", "adaptive", "--draft-coupling", "on",
            "--prefix-resume", "nearest",
        ],
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [4, 8, 16],
    },
    "qfn-iq5r-v4-pp2": {
        "served_name": "qwen3.8-flash-next-iq5r-v4",
        "model": "/mnt/gostar_data/models/qwen3.8-flash-next-iq5r-v4/qwen3.8-flash-next-iq5r-v4.rad",
        "args": [
            "--tp", "4", "--pp", "2", "--pp-split", "25,23", "--tp-wire", "exact",
            "--ngram-placement", "disk", "--vision-tower-placement", "vram", "--kv-cache-dtype", "bf16",
            "--max-num-seqs", "32", "--max-model-len", "262144",
            "--max-num-batched-tokens", "6144", "--prefix-cache-mib", "16384", "--prefix-cache-ttl", "0",
            "--checkpoint-policy", "tip-only", "--checkpoint-interval", "6144", "--checkpoint-slots", "auto",
            "--num-speculative-tokens", "6", "--draft-window", "adaptive", "--draft-coupling", "on",
            "--prefix-resume", "nearest",
        ],
        "optional_args": ["--prefill-room-gate", "on"],
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [8, 32],
    },
    "nemochonk-nano-pp2": {
        "served_name": "nemochonk-nano-95b-a7b",
        "model": "/mnt/gostar_data/models/NemoChonk-Nano-95B-A7B-Preview-radiance/nemochonk-nano-95b-a7b-preview-native-i8head.rad",
        "yaml_cfg": {
            "tp": 4, "pp": 2, "pp-split": "20,20", "mm-max-patches": 0, "tp-wire": "exact",
            "kv-cache-dtype": "fp8", "placement": "expert_tiered", "host-pool-mib": 8000,
            "max-num-seqs": 4, "max-model-len": 262144, "max-num-batched-tokens": 4096,
            "prefill-span": 8, "checkpoint-interval": 4096, "prefix-cache-mib": 4096,
            "prefix-resume": "nearest", "checkpoint-policy": "tip-only", "checkpoint-slots": 16,
            "num-speculative-tokens": 7, "draft-verify": "traversal", "draft-window": "fixed",
            "draft-coupling": "on", "draft-depth": "adaptive", "draft-depth-load": "on",
            "draft-depth-load-from": 4, "draft-depth-max": 4,
            "plugin-options": {"mistrallarge5": {
                "draft-vocab": "/mnt/gostar_data/models/NemoChonk-Nano-95B-A7B-Preview-radiance/draft-vocab.txt",
                "draft-vocab-rows": 49152,
            }},
        },
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [4],
    },
    "nemochonk-flash-pp2": {
        "served_name": "nemochonk-flash-422b-pruned",
        "model": "/mnt/gostar_data/models/NemoChonk-Flash-422B-IQ3R-S-Pruned-RAD/nemochonk-flash-422b-iq3r-s-pruned.rad",
        "yaml_cfg": {
            "tp": 4, "pp": 2, "pp-split": "30,22", "tp-wire": "exact",
            "kv-cache-dtype": "fp8", "weight-prefetch": "off",
            "placement": "expert_tiered", "host-pool-mib": 72500,
            "vision-tower-placement": "ram", "embedding-placement": "ram",
            "gpu-headroom-mib": 64, "host-headroom-mib": 2048,
            "max-num-seqs": 2, "max-model-len": 262144, "max-num-batched-tokens": 12288,
            "prefill-span": 1, "prefill-interleave": 0,
            "prefix-cache-mib": 4096, "prefix-cache-ttl": 0, "prefix-resume": "nearest",
            "checkpoint-interval": 12288, "checkpoint-policy": "tip-only",
            "num-speculative-tokens": 4, "draft-verify": "traversal", "draft-coupling": "on",
            "draft-depth": "adaptive", "draft-depth-load": "on",
            "draft-window": "fixed", "draft-depth-lag": 1,
            "draft-depth-load-from": 4, "draft-depth-max": 4,
            "plugin-options": {"mistrallarge5": {
                "draft-vocab": "/mnt/gostar_data/models/NemoChonk-Flash-422B-IQ3R-S-RAD/nemochonk-draft-vocab.txt",
                "draft-vocab-rows": 49152,
                "expert-split": "width",
            }},
        },
        "prefill_lens": {"64k": 256000},
        "depth_lens": {"32k": 128000},
        "concs": [2],
        "vision_bench": True,
    },
    "muse-glimmer-iq6r-pp2": {
        "served_name": "muse-glimmer-1.5-30b-iq6r-df2",
        "model": "/mnt/gostar_data/build/muse-iq6r/publish/model/muse-glimmer-1.5-30b-iq6r-v4-radiance/muse-glimmer-1.5-30b-iq6r-v4-df2.rad",
        "yaml_cfg": {
            "override-chat-template": "/mnt/gostar_data/models/muse-glimmer-1.5-30b-iq4r-rtn/chat_template.radiance.jinja",
            "tp": 4, "pp": 2, "pp-split": "26,26", "tp-wire": "exact",
            "kv-cache-dtype": "bf16", "embedding-placement": "vram",
            "gpu-headroom-mib": 64,
            "max-model-len": 262144, "max-num-seqs": 16, "max-num-batched-tokens": 2048,
            "num-speculative-tokens": "auto", "draft-window": "fixed", "draft-coupling": "on",
        },
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [4, 8, 16],
        "vision_bench": True,
    },
    "muse-glimmer-iq6r-tp4": {
        "served_name": "muse-glimmer-1.5-30b-iq6r-df2",
        "model": "/mnt/gostar_data/build/muse-iq6r/publish/model/muse-glimmer-1.5-30b-iq6r-v4-radiance/muse-glimmer-1.5-30b-iq6r-v4-df2.rad",
        "gpus": GPUS,
        "yaml_cfg": {
            "override-chat-template": "/mnt/gostar_data/models/muse-glimmer-1.5-30b-iq4r-rtn/chat_template.radiance.jinja",
            "tp": 4, "tp-wire": "exact",
            "kv-cache-dtype": "bf16", "embedding-placement": "vram",
            "gpu-headroom-mib": 64,
            "max-model-len": 262144, "max-num-seqs": 16, "max-num-batched-tokens": 2048,
            "num-speculative-tokens": "auto", "draft-window": "fixed", "draft-coupling": "on",
        },
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [4, 8, 16],
        "vision_bench": True,
    },
    "hy41-flash-pp2": {
        "served_name": "hy4.1-flash-iq4r-cand-d",
        "model": "/mnt/gostar_data/build/hy4-iq4r/hy4.1-flash-cand-d-best.rad",
        "env": {"RADIANCE_HY4_ENGRAM_EPS": "f32"},
        "yaml_cfg": {
            "tp": 4, "pp": 2, "pp-split": "21,21", "tp-wire": "exact",
            "kv-cache-dtype": "bf16", "ngram-placement": "ram-fit",
            "embedding-placement": "ram", "gpu-headroom-mib": 32,
            "max-model-len": 262144, "max-num-seqs": 4, "max-num-batched-tokens": 2048,
            "num-speculative-tokens": 4, "draft-window": "fixed",
            "draft-coupling": "on", "draft-verify": "traversal", "draft-suffix": "on",
        },
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [4],
    },
    "hy41-flash-tp4": {
        "served_name": "hy4.1-flash-iq4r-cand-d",
        "model": "/mnt/gostar_data/build/hy4-iq4r/hy4.1-flash-cand-d-best.rad",
        "gpus": GPUS,
        "env": {"RADIANCE_HY4_ENGRAM_EPS": "f32"},
        "yaml_cfg": {
            "tp": 4, "tp-wire": "exact",
            "kv-cache-dtype": "bf16", "ngram-placement": "disk",
            "embedding-placement": "ram", "gpu-headroom-mib": 32,
            "max-model-len": 262144, "max-num-seqs": 4, "max-num-batched-tokens": 4095,
            "num-speculative-tokens": 4, "draft-window": "fixed",
            "draft-coupling": "on", "draft-verify": "traversal", "draft-suffix": "on",
        },
        "prefill_lens": {"32k": 128000, "128k": 512000},
        "depth_lens": {"32k": 128000, "64k": 256000},
        "concs": [4],
    },
    "hy41-flash-tp2": {
        "served_name": "hy4.1-flash-iq4r-cand-d",
        "model": "/mnt/gostar_data/build/hy4-iq4r/hy4.1-flash-cand-d-best.rad",
        "gpus": GPUS[:2],
        "env": {
            "RADIANCE_HY4_ENGRAM_EPS": "f32",
            "GPU_MAX_ALLOC_PERCENT": "100",
            "GPU_MAX_HEAP_SIZE": "100",
        },
        "yaml_cfg": {
            "tp": 2, "tp-wire": "exact",
            "kv-cache-dtype": "bf16", "placement": "expert_tiered",
            "host-pool-mib": 50000, "weights-disk-tier": True,
            "ngram-placement": "disk", "embedding-placement": "ram",
            "gpu-headroom-mib": 64,
            "max-model-len": 131072, "max-num-seqs": 4, "max-num-batched-tokens": 2048,
            "num-speculative-tokens": 4, "draft-window": "fixed",
            "draft-coupling": "on", "draft-verify": "traversal", "draft-suffix": "on",
        },
        "prefill_lens": {"32k": 128000, "64k": 256000},
        "depth_lens": {"32k": 128000},
        "concs": [4],
    },
}

P_DECODE_PROMPTS = {
    "prose": (
        "Explain how pipeline parallelism and tensor parallelism work together in "
        "distributed LLM inference, including scheduling bubbles, micro-batching, "
        "and KV cache sharding."
    ),
    "code": (
        "Write a clean C++20 thread-safe bounded ring buffer template class with "
        "push, try_pop, and shutdown methods using std::mutex and std::condition_variable, "
        "plus a short usage example."
    ),
}


def load_corpus(repo_root):
    parts = []
    for rel in (
        "spec.md",
        "CMakeLists.txt",
        "core/engine.cpp",
        "core/sched/scheduler.cpp",
        "arch/mistrallarge5/mistrallarge5.cpp",
        "arch/qwen4exp_fp8/qwen4exp_fp8.cpp",
        "docs/GUIDE.md",
    ):
        p = os.path.join(repo_root, rel)
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                parts.append(f.read())
    blob = "\n".join(parts)
    if not blob:
        raise RuntimeError(f"no corpus files found under {repo_root}")
    return blob


def render_yaml(cfg_dict, indent=0):
    sp = "  " * indent
    out = []
    for k, v in cfg_dict.items():
        if isinstance(v, dict):
            out.append(f"{sp}{k}:")
            out.extend(render_yaml(v, indent + 1))
        elif isinstance(v, bool):
            out.append(f"{sp}{k}: {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            out.append(f"{sp}{k}: {v}")
        else:
            out.append(f"{sp}{k}: {json.dumps(str(v))}")
    return out


def rad_yaml_supports(build_dir, flag):
    h = subprocess.run([f"{build_dir}/bin/rad-yaml", "--help"], capture_output=True, text=True)
    return flag in (h.stdout + h.stderr)


def make_gradient_png(w, h):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    rows = []
    for y in range(h):
        g = (y * 255) // max(h - 1, 1)
        row = bytearray(1 + w * 3)
        for x in range(w):
            i = 1 + x * 3
            row[i] = (x * 255) // max(w - 1, 1)
            row[i + 1] = g
            row[i + 2] = ((x + y) * 127) // max(w + h - 2, 1)
        rows.append(bytes(row))
    raw = b"".join(rows)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b"")


def run_vision_bench(port, served_name):
    """Benchmark small (128x128), large uncached (1024x1024), and cached repeat over HTTP keep-alive."""
    small_b64 = base64.b64encode(make_gradient_png(128, 128)).decode()
    large_b64 = base64.b64encode(make_gradient_png(1024, 1024)).decode()
    cases = [
        ("small_128", small_b64, "Briefly describe the dominant colors in this image."),
        ("large_1024_cold", large_b64, "Briefly describe the gradient pattern in this image."),
        ("large_1024_repeat", large_b64, "What colors appear in the four corners of this image?"),
    ]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    out = {}
    try:
        for name, b64, text in cases:
            payload = {
                "model": served_name,
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 64,
                "temperature": 0,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": text},
                    ],
                }],
            }
            t0 = time.time()
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err = resp.read().decode(errors="replace")
                raise RuntimeError(f"vision bench {name} HTTP {resp.status}: {err[:200]}")
            ttft = None
            usage = {}
            saw_done = False
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="replace").strip()
                if not s:
                    if saw_done:
                        break
                    continue
                if not s.startswith("data:"):
                    continue
                data = s[5:].strip()
                if data == "[DONE]":
                    saw_done = True
                    continue
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices and ttft is None:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        ttft = time.time() - t0
            resp.read()
            resp.close()
            wall = time.time() - t0
            pt = usage.get("prompt_tokens", 0)
            gt = usage.get("completion_tokens", 0)
            dec_s = max(wall - (ttft or wall), 1e-6)
            out[name] = {
                "prompt_tokens": pt,
                "gen_tokens": gt,
                "ttft_s": round(ttft or wall, 3),
                "wall_s": round(wall, 3),
                "dec_tps": round(gt / dec_s, 1) if gt else 0.0,
            }
            print(
                f"  vis-{name:<17s}: prompt={pt:5d} gen={gt:3d} ttft={out[name]['ttft_s']:5.2f}s "
                f"wall={wall:5.2f}s dec_tps={out[name]['dec_tps']:5.1f}",
                flush=True,
            )
    finally:
        conn.close()
    return out


def parse_memory(log_path):
    mem = {}
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for l in f:
            if "vram split" in l:
                m = re.search(r"weights\s+([0-9.]+)\s+GiB.*KV cache\s+([0-9.]+)\s+GiB", l)
                if m:
                    mem["vram_weights_gib"] = float(m.group(1))
                    mem["vram_kv_gib"] = float(m.group(2))
            elif "activation arena:" in l:
                m = re.search(r"of\s+([0-9.]+)\s+GiB", l)
                if m:
                    mem["arena_gib"] = float(m.group(1))
            elif "pinned by this process" in l:
                m = re.search(r"pinned by this process\s+([0-9.]+)\s+GiB", l)
                if m:
                    mem["pinned_gib"] = float(m.group(1))
    return mem


def bench_one(version, model_key, build_dir, repo_root, port, out_root):
    spec = MODELS[model_key]
    corpus = load_corpus(repo_root)
    base_url = f"http://127.0.0.1:{port}"
    log_dir = f"/mnt/gostar_data/tmp/mesh-ab/std-{version}"
    os.makedirs(log_dir, exist_ok=True)
    cfg_path = os.path.join(log_dir, f"{model_key}.yaml")
    log_path = os.path.join(log_dir, f"{model_key}.log")

    def stats():
        with urllib.request.urlopen(f"{base_url}/stats", timeout=15) as r:
            return json.loads(r.read().decode())

    def req_one(prompt, max_tok):
        body = {
            "model": spec["served_name"],
            "prompt": prompt,
            "max_tokens": max_tok,
            "temperature": 0,
            "ignore_eos": True,
        }
        req = urllib.request.Request(
            f"{base_url}/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as resp:
            out = json.loads(resp.read().decode())
        return time.time() - t0, out["usage"]["prompt_tokens"], out["usage"]["completion_tokens"]

    if "yaml_cfg" in spec:
        cfg_obj = {
            "server": {
                "radiance-home": f"{build_dir}/radiance_home",
                "host": "127.0.0.1",
                "port": port,
            },
            "models": {
                spec["served_name"]: {"model": spec["model"], **spec["yaml_cfg"]},
            },
        }
        with open(cfg_path, "w") as f:
            f.write("\n".join(render_yaml(cfg_obj)) + "\n")
    else:
        cmd = [
            f"{build_dir}/bin/rad-yaml",
            "--model", spec["model"],
            "--radiance-home", f"{build_dir}/radiance_home",
            "--served-model-name", spec["served_name"],
            "--host", "127.0.0.1",
            "--port", str(port),
        ] + list(spec["args"])
        opt = spec.get("optional_args", [])
        if opt and rad_yaml_supports(build_dir, opt[0]):
            cmd.extend(opt)

        ry = subprocess.run(cmd, capture_output=True, text=True, check=True)
        with open(cfg_path, "w") as f:
            f.write(ry.stdout)

    print(f"=== BENCH {version} | {model_key} ({build_dir}) ===", flush=True)
    scope_name = re.sub(r"[^a-zA-Z0-9_-]", "-", f"mesh-std-{version}-{model_key}-{port}")
    scope_gpus = spec.get("gpus", GPUS)
    proc_env = {**os.environ, **spec["env"]} if spec.get("env") else None
    with open(log_path, "w") as lf:
        p = subprocess.Popen(
            [GPU_SCOPE, scope_name, *scope_gpus, "--",
             f"{build_dir}/bin/radiance", "--config", cfg_path],
            stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid, env=proc_env,
        )

    result = {
        "version": version,
        "model": model_key,
        "served_name": spec["served_name"],
        "build_dir": build_dir,
        "memory": {},
        "prefill": {},
        "decode_c1": {},
        "decode_depth": {},
        "decode_conc": {},
    }
    try:
        ready = False
        for _ in range(120):
            if p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(3)
        if not ready:
            with open(log_path, encoding="utf-8", errors="replace") as lf:
                for l in lf:
                    if any(k in l for k in ("E ", "E[", "aborted", "out of memory")):
                        print(" ", l.strip()[:160], flush=True)
            raise RuntimeError(f"failed to start {version} / {model_key}")

        result["memory"] = parse_memory(log_path)
        print(f"  mem          : {result['memory']}", flush=True)

        # 1. Cold prefills (max_tokens=1)
        for label, nchars in spec["prefill_lens"].items():
            prompt = f"[pf-{label}-const] " + ((corpus + "\n") * ((nchars // len(corpus)) + 2))[:nchars]
            s0 = stats()
            dt, pt, _ = req_one(prompt, 1)
            s1 = stats()
            ss = max((s1["step_ns"] - s0["step_ns"]) / 1e9, 1e-6)
            result["prefill"][label] = {
                "prompt_tokens": pt,
                "step_s": round(ss, 3),
                "step_tps": round(pt / ss, 1),
                "wall_s": round(dt, 3),
            }
            print(f"  prefill-{label:<4s} : prompt={pt:6d} step={ss:5.2f}s step_tps={pt/ss:7.0f} wall={dt:5.2f}s", flush=True)

        # 2. Shallow C=1 decode (prose + code prompts)
        c1_tok = spec.get("c1_max_tok", 2048)
        depth_tok = spec.get("depth_max_tok", 2048)
        conc_tok = spec.get("conc_max_tok", 2048)
        c1_res = {}
        for kind, ptext in P_DECODE_PROMPTS.items():
            s0 = stats()
            dt, pt, gt = req_one(f"[c1-{kind}-const] " + ptext, c1_tok)
            s1 = stats()
            ds = max((s1["step_ns_decode"] - s0["step_ns_decode"]) / 1e9, 1e-6)
            steps = max(s1["steps_decode"] - s0["steps_decode"], 1)
            c1_res[kind] = {
                "gen_tokens": gt,
                "decode_s": round(ds, 3),
                "tps": round(gt / ds, 1),
                "steps": steps,
                "ms_step": round(ds * 1000.0 / steps, 2),
                "wall_s": round(dt, 3),
            }
            print(
                f"  decode-C1-{kind:<5s}: gen={gt:4d} tps={gt/ds:6.1f} steps={steps:4d} "
                f"ms/step={ds*1000/steps:5.2f} wall={dt:5.2f}s",
                flush=True,
            )
        c1_res["mean_tps"] = round(sum(v["tps"] for v in c1_res.values() if isinstance(v, dict)) / len(P_DECODE_PROMPTS), 1)
        c1_res["mean_ms_step"] = round(sum(v["ms_step"] for v in c1_res.values() if isinstance(v, dict)) / len(P_DECODE_PROMPTS), 2)
        result["decode_c1"] = c1_res

        # 3. Decode at depth (32K / 64K cold prompt -> depth_tok decode)
        for label, nchars in spec["depth_lens"].items():
            prompt = f"[depth-{label}-const] " + ((corpus + "\n") * ((nchars // len(corpus)) + 2))[:nchars]
            s0 = stats()
            dt, pt, gt = req_one(prompt, depth_tok)
            s1 = stats()
            ds = max((s1["step_ns_decode"] - s0["step_ns_decode"]) / 1e9, 1e-6)
            steps = max(s1["steps_decode"] - s0["steps_decode"], 1)
            result["decode_depth"][label] = {
                "prompt_tokens": pt,
                "gen_tokens": gt,
                "decode_s": round(ds, 3),
                "decode_tps": round(gt / ds, 1),
                "steps": steps,
                "ms_step": round(ds * 1000.0 / steps, 2),
                "wall_s": round(dt, 3),
            }
            print(
                f"  depth-{label:<4s}   : prompt={pt:6d} gen={gt:3d} dec={ds:5.2f}s "
                f"tps={gt/ds:6.1f} steps={steps:3d} ms/step={ds*1000/steps:5.2f} wall={dt:5.2f}s",
                flush=True,
            )

        # 4. Concurrent decode (C=8, C=32)
        for conc in spec["concs"]:
            s0 = stats()
            t0 = time.time()
            lats, tot_g, errs = [], 0, 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [ex.submit(req_one, f"[c{conc}-const-{i}] " + P_DECODE_PROMPTS["prose"], conc_tok) for i in range(conc)]
                for f in concurrent.futures.as_completed(futs):
                    try:
                        dt_i, _, gt_i = f.result()
                        lats.append(dt_i)
                        tot_g += gt_i
                    except Exception as e:
                        errs += 1
                        print(f"    ERR C={conc}: {e}", flush=True)
            wall = max(time.time() - t0, 1e-6)
            s1 = stats()
            lats.sort()
            p50 = lats[len(lats) // 2] if lats else 0.0
            pmax = lats[-1] if lats else 0.0
            ds = max((s1["step_ns_decode"] - s0["step_ns_decode"]) / 1e9, 1e-6)
            steps = max(s1["steps_decode"] - s0["steps_decode"], 1)
            result["decode_conc"][f"C{conc}"] = {
                "gen_tokens": tot_g,
                "agg_tps": round(tot_g / wall, 1),
                "step_tps": round(tot_g / ds, 1),
                "steps": steps,
                "ms_step": round(ds * 1000.0 / steps, 2),
                "wall_s": round(wall, 3),
                "p50_s": round(p50, 3),
                "max_s": round(pmax, 3),
                "errs": errs,
            }
            print(
                f"  decode-C{conc:<2d}   : gen={tot_g:5d} agg_tps={tot_g/wall:6.1f} "
                f"step_tps={tot_g/ds:6.1f} steps={steps:3d} ms/step={ds*1000/steps:5.2f} "
                f"wall={wall:5.2f}s p50={p50:5.2f}s errs={errs}",
                flush=True,
            )

        # 5. Optional vision benchmark (keep-alive HTTP for scoped vision cache hit)
        if spec.get("vision_bench"):
            result["vision"] = run_vision_bench(port, spec["served_name"])
            cache_hit = False
            with open(log_path, encoding="utf-8", errors="replace") as lf:
                for l in lf:
                    if "vision cache reused" in l:
                        cache_hit = True
            result["vision"]["cache_hit_logged"] = cache_hit
            print(f"  vis-cache-hit: {cache_hit}", flush=True)

        out_dir = os.path.join(out_root, version)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{model_key}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  saved        : {out_path}", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            p.wait(timeout=30)
        except Exception:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
        print(f"=== DONE {version} | {model_key} ===", flush=True)


def write_summary(out_root):
    versions = sorted(
        d for d in os.listdir(out_root)
        if os.path.isdir(os.path.join(out_root, d))
    )
    by_model = {}
    for v in versions:
        vdir = os.path.join(out_root, v)
        for fn in sorted(os.listdir(vdir)):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(vdir, fn)) as f:
                d = json.load(f)
            by_model.setdefault(d["model"], []).append(d)

    lines = ["# radiance-mesh benchmark results", ""]
    for mkey in sorted(by_model):
        lines.append(f"## {mkey}")
        lines.append("")
        lines.append(
            "| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for d in sorted(by_model[mkey], key=lambda x: x["version"]):
            pf = d.get("prefill", {})
            pf32 = pf.get("32k", {})
            pf64 = pf.get("64k", {})
            pf128 = pf.get("128k", {})
            c1 = d.get("decode_c1", {})
            c1p = c1.get("prose", {})
            c1c = c1.get("code", {})
            dp32 = d.get("decode_depth", {}).get("32k", {})
            dp64 = d.get("decode_depth", {}).get("64k", {})
            conc_str = " / ".join(
                f"{ck}: {cv.get('agg_tps', 0):.1f} ({cv.get('ms_step', 0):.2f}ms)"
                for ck, cv in sorted(d.get("decode_conc", {}).items())
            )
            pf_fmt = lambda x: f"{x['step_tps']:.0f} t/s ({x['wall_s']:.2f}s)" if x else "-"
            d_fmt = lambda x: f"{x['decode_tps']:.1f} t/s ({x['ms_step']:.2f}ms)" if x else "-"
            p_fmt = lambda x: f"{x['tps']:.1f} t/s ({x['ms_step']:.2f}ms)" if x else "-"
            c1p_str = p_fmt(c1p) if c1p else f"{c1.get('mean_tps', 0):.1f} t/s ({c1.get('mean_ms_step', 0):.2f}ms)"
            lines.append(
                f"| `{d['version']}` "
                f"| {pf_fmt(pf32)} "
                f"| {pf_fmt(pf64)} "
                f"| {pf_fmt(pf128)} "
                f"| {c1p_str} "
                f"| {p_fmt(c1c)} "
                f"| {d_fmt(dp32)} "
                f"| {d_fmt(dp64)} "
                f"| {conc_str or '-'} |"
            )
        lines.append("")

    vis_rows = []
    for mkey in sorted(by_model):
        for d in sorted(by_model[mkey], key=lambda x: x["version"]):
            vis = d.get("vision")
            if not vis:
                continue
            vis_rows.append((mkey, d["version"], vis))
    if vis_rows:
        lines.append("## Vision benchmarks (keep-alive, `--vision-tower-placement ram`)")
        lines.append("")
        lines.append(
            "| Model | Version | 128x128 ttft (wall) | 1024x1024 cold ttft (wall) | 1024x1024 repeat ttft (wall) | cache hit |"
        )
        lines.append("|---|---|---|---|---|---|")
        v_fmt = lambda x: f"{x['ttft_s']:.2f}s ({x['wall_s']:.2f}s)" if x else "-"
        for mkey, ver, vis in vis_rows:
            lines.append(
                f"| {mkey} | `{ver}` "
                f"| {v_fmt(vis.get('small_128'))} "
                f"| {v_fmt(vis.get('large_1024_cold'))} "
                f"| {v_fmt(vis.get('large_1024_repeat'))} "
                f"| {'yes' if vis.get('cache_hit_logged') else 'no'} |"
            )
        lines.append("")

    sum_path = os.path.join(out_root, "SUMMARY.md")
    with open(sum_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Updated {sum_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--models", default="qwen4-iq6r-pp2,qfn-iqr-v4-pp2,qfn-iq5r-v4-pp2")
    ap.add_argument("--port", type=int, default=8105)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_root = args.out or os.path.join(repo_root, "bench", "results")
    for mkey in [m.strip() for m in args.models.split(",") if m.strip()]:
        if mkey not in MODELS:
            raise SystemExit(f"unknown model key: {mkey} (choices: {', '.join(MODELS)})")
        bench_one(args.version, mkey, args.build, repo_root, args.port, out_root)
    write_summary(out_root)


if __name__ == "__main__":
    main()
