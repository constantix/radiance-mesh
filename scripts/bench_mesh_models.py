#!/usr/bin/env python3
"""Standard model-specific PP2xTP2 benchmark for radiance-mesh.

Writes JSON results under bench/results/<version>/<model>.json and regenerates
bench/results/SUMMARY.md comparing every published version side-by-side.
"""
import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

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
}

P_DEC = (
    "Explain how pipeline parallelism and tensor parallelism work together in "
    "distributed LLM inference, including scheduling bubbles, micro-batching, "
    "and KV cache sharding."
)


def load_corpus(repo_root):
    parts = []
    for rel in ("spec.md", "CMakeLists.txt", "arch/mistrallarge5/mistrallarge5.cpp"):
        p = os.path.join(repo_root, rel)
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                parts.append(f.read())
    blob = "\n".join(parts)
    if not blob:
        raise RuntimeError(f"no corpus files found under {repo_root}")
    return blob


def rad_yaml_supports(build_dir, flag):
    h = subprocess.run([f"{build_dir}/bin/rad-yaml", "--help"], capture_output=True, text=True)
    return flag in (h.stdout + h.stderr)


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
        with urllib.request.urlopen(req, timeout=300) as resp:
            out = json.loads(resp.read().decode())
        return time.time() - t0, out["usage"]["prompt_tokens"], out["usage"]["completion_tokens"]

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
    with open(log_path, "w") as lf:
        p = subprocess.Popen(
            [GPU_SCOPE, scope_name, *GPUS, "--",
             f"{build_dir}/bin/radiance", "--config", cfg_path],
            stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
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

        # 2. Shallow C=1 decode (3 runs, 256 tok each)
        ms_list, tps_list, step_list = [], [], []
        for i in range(3):
            s0 = stats()
            dt, pt, gt = req_one(f"[c1-const-{i}] " + P_DEC, 256)
            s1 = stats()
            ds = max((s1["step_ns_decode"] - s0["step_ns_decode"]) / 1e9, 1e-6)
            steps = max(s1["steps_decode"] - s0["steps_decode"], 1)
            ms_list.append(ds * 1000.0 / steps)
            tps_list.append(gt / ds)
            step_list.append(steps)
        result["decode_c1"] = {
            "tps_runs": [round(x, 1) for x in tps_list],
            "ms_step_runs": [round(x, 2) for x in ms_list],
            "steps_runs": step_list,
            "mean_tps": round(sum(tps_list) / len(tps_list), 1),
            "mean_ms_step": round(sum(ms_list) / len(ms_list), 2),
        }
        print(
            f"  decode-C1    : mean_tps={result['decode_c1']['mean_tps']:6.1f} "
            f"mean_ms/step={result['decode_c1']['mean_ms_step']:5.2f} runs={result['decode_c1']['ms_step_runs']}",
            flush=True,
        )

        # 3. Decode at depth (32K / 64K cold prompt -> 256 tok decode)
        for label, nchars in spec["depth_lens"].items():
            prompt = f"[depth-{label}-const] " + ((corpus + "\n") * ((nchars // len(corpus)) + 2))[:nchars]
            s0 = stats()
            dt, pt, gt = req_one(prompt, 256)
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
                futs = [ex.submit(req_one, f"[c{conc}-const-{i}] " + P_DEC, 256) for i in range(conc)]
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
            "| Version | 32K prefill | 128K prefill | C=1 dec | 32K-depth dec | 64K-depth dec | C=8 agg | C=32 agg |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for d in sorted(by_model[mkey], key=lambda x: x["version"]):
            pf32 = d["prefill"].get("32k", {})
            pf128 = d["prefill"].get("128k", {})
            c1 = d["decode_c1"]
            dp32 = d["decode_depth"].get("32k", {})
            dp64 = d["decode_depth"].get("64k", {})
            c8 = d["decode_conc"].get("C8", {})
            c32 = d["decode_conc"].get("C32", {})
            lines.append(
                f"| `{d['version']}` "
                f"| {pf32.get('step_tps', 0):.0f} t/s ({pf32.get('wall_s', 0):.2f}s) "
                f"| {pf128.get('step_tps', 0):.0f} t/s ({pf128.get('wall_s', 0):.2f}s) "
                f"| {c1.get('mean_tps', 0):.1f} t/s ({c1.get('mean_ms_step', 0):.2f}ms) "
                f"| {dp32.get('decode_tps', 0):.1f} t/s ({dp32.get('ms_step', 0):.2f}ms) "
                f"| {dp64.get('decode_tps', 0):.1f} t/s ({dp64.get('ms_step', 0):.2f}ms) "
                f"| {c8.get('agg_tps', 0):.1f} t/s ({c8.get('ms_step', 0):.2f}ms) "
                f"| {c32.get('agg_tps', 0):.1f} t/s ({c32.get('ms_step', 0):.2f}ms) |"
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
