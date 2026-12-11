# Serve DeepSeek-V4.1-Flash with vLLM (TorchTPU) on Trillium TPU (Disaggregated 1P1D, Real-Data Benchmark)

In this guide, we show how to serve DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash`, 522B total / 384 routed MXFP4 experts + FP8 shared expert, Multi-head Latent Attention, host-offloaded Engram tables, 3-layer DSpark MTP) with vLLM using the **TorchTPU** backend on Trillium (TPU v6e) using GKE, and benchmark it on **real Python codebase prompts** via `/v1/chat/completions` to measure realistic **DSpark** speculative decoding performance.

We deploy it as a disaggregated prefill/decode pair (**1P1D**) across two multi-host **ct6e-standard-4t** node pools (`4x8` topology each: 16 hosts, 64 TPU v6e chips in total) using Kubernetes **LeaderWorkerSet**, with **Data Parallelism (DP) size of 32**, **Expert Parallelism (EP) size of 32**, and **Tensor Parallelism (TP) size of 1** per role, **20-layer CED Prefill**, **Raiden Stage-3 KV transfer** between the roles, **Probabilistic DSpark** (`K=5`) speculative decoding on the decode role, and a `toy_proxy_server.py` front-end proxy.

## Available Benchmark Recipes

Both recipes share the exact same 1P1D server deployment ([deepseek_v41_flash-1p1d.yaml](./deepseek_v41_flash-1p1d.yaml)) and pinned container image, and differ only in the Step 8 benchmark dataset:

| Recipe | Prompt Dataset | Benchmark Client | Guide |
| :---- | :---- | :---- | :---- |
| **Random-Data Benchmark** | Synthetic random tokens (`--dataset-name random`, `12.3-17.2%` DSpark acceptance) | `vllm bench serve` | [README.md](./README.md) |
| **Real-Data Benchmark** (this guide) | Real Python codebase prompts (`/v1/chat/completions`, `29.6-39.9%` DSpark acceptance) | Streaming `/v1/chat/completions` client | [README-real-data.md](./README-real-data.md) |

## Verified Models

| Model | Precision / Spec Decode | Topology (Chips) | Max Context | HuggingFace |
| :---- | :---- | :---- | :---- | :---- |
| DeepSeek-V4.1-Flash | W4A8 FP4 MoE (`e4m3b11fnuz`), FP8 KV & Indexer, Probabilistic DSpark `K=5` | `1P(4x8) + 1D(4x8)` (64× `ct6e-standard-4t`) | `524,288` | [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) |

> [!NOTE]
> A `4x4` (16-chip) v6e slice cannot fit the 40-layer decode engine in 31.24 GiB HBM per chip (HBM OOM at MoE layer 30/40). `4x8` (32 chips) is the minimum slice size for the decode role, and `1P(4x8) + 1D(4x8)` (64 chips) fits `max_model_len=524,288` at `--gpu-memory-utilization=0.85` with `7.11-7.17 GiB` free HBM and `733,099` KV tokens/rank (`1.40x` @ 524K) on decode.

## Pinned Source Commits & Runtime Stack

To reproduce the exact verified build and benchmark numbers, use these pinned commits and runtime versions:

| Component | Repository / Source | Exact Ref / Commit |
| :---- | :---- | :---- |
| `vllm-torchtpu` | [`Ardiegon/vllm-torchtpu`](https://github.com/Ardiegon/vllm-torchtpu) (fork of `vllm-project/vllm-torchtpu`, base branch `cpk/dsv41-v6e`) | Tag **`dsv41-flash/v6e-1p1d-2026-12-10`** (commit `83e4c1cae18c1fe6cbc15af62dea40423ed44af9`, 2 commits on top of `cpk/dsv41-v6e` @ `329e72af0b2687c648e00819236e007cda8cf41c`) |
| `vLLM` | `https://github.com/vllm-project/vllm` | Tag **`v0.33.0`** (`4ba787ec99`) + 4 patches in `vllm-torchtpu/benchmarks/dsv41_tpu7x/patches/vllm-v0.33.0/0001..0004` |
| Runtime wheels | Pinned in `vllm-torchtpu/pyproject.toml` | `torch==2.13.0`, `torchvision==0.28.0`, `torch_tpu==0.2.0`, `libtpu==0.0.50`, `tpu-sync-torch==0.0.1.dev20261029081917`, `jax==0.11.2`, `jaxlib==0.11.2` |
| Checkpoint | Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` | 48 safetensors shards (~475 GiB) |

## Prerequisites

1. A GKE cluster with TPU v6e (Trillium) support, the **LeaderWorkerSet (LWS)** API, and **Workload Identity** enabled, plus at least one CPU node for the proxy and benchmark client.
2. Cluster policy allowing `hostNetwork: true` and `privileged: true` on TPU worker pods (required by Raiden's transport server to map host data NICs to NUMA nodes via `/sys/class/net/<nic>/device/numa_node` and to raise `vm.max_map_count`).
3. `gcloud`, `kubectl`, and `docker` (with BuildKit) installed and configured.
4. A GCS bucket in the same region as your GKE cluster to store the 475 GiB checkpoint (~3-8 min parallel shard copy into `/dev/shm` per host, automatically cleaned up by an in-pod 4-rank watcher once loaded into HBM/host Engram tables).

---

## Step 1: Define Parameters

```shell
export PROJECT_ID="<YOUR_PROJECT_ID>"
export CLUSTER_NAME="<YOUR_CLUSTER_NAME>"
export REGION="<YOUR_REGION>"
export ZONE="<YOUR_ZONE>"
export IMAGE_REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/<YOUR_AR_REPO>"
export IMAGE_URI="${IMAGE_REGISTRY}/vllm-tpu:dsv41-v6e-1p1d"
export GCS_MODEL_BUCKET="<YOUR_GCS_MODEL_BUCKET>"
export PREFILL_NODEPOOL="dsv41-v6e-prefill-pool"
export DECODE_NODEPOOL="dsv41-v6e-decode-pool"
export NAMESPACE="vllm-dsv41-flash"   # the namespace used in the manifests
```

> [!NOTE]
> Keep the image tag `vllm-tpu:dsv41-v6e-1p1d`; the manifests reference it as `<REGISTRY>/vllm-tpu:dsv41-v6e-1p1d`.

---

## Step 2: Create the TPU Node Pools

Create two `4x8` Trillium (TPU v6e) node pools, one for prefill and one for decode (8 nodes with 4 chips each = 32 chips per pool, 64 chips total):

```shell
for POOL in ${PREFILL_NODEPOOL} ${DECODE_NODEPOOL}; do
  gcloud container node-pools create ${POOL} \
      --project=${PROJECT_ID} \
      --location=${REGION} \
      --node-locations=${ZONE} \
      --num-nodes=8 \
      --machine-type=ct6e-standard-4t \
      --tpu-topology=4x8 \
      --cluster=${CLUSTER_NAME}
done
```

---

## Step 3: Build the Container Image

Check out `vllm-torchtpu` at tag `dsv41-flash/v6e-1p1d-2026-12-10` (`83e4c1cae1`), check out `vllm` at `v0.33.0` (`4ba787ec99`), apply the 4 DeepSeek-V4.1 patches tracked in `vllm-torchtpu`, and build the `--target dev` image (which includes `gcc`, `gcloud`, the full `vllm-torchtpu` + `vllm` Python source trees used as the prompt corpus, and all pinned TorchTPU/Raiden runtime wheels from `pyproject.toml`):

```shell
rm -rf /tmp/vllm-torchtpu /tmp/vllm

git clone https://github.com/Ardiegon/vllm-torchtpu.git /tmp/vllm-torchtpu
git -C /tmp/vllm-torchtpu checkout dsv41-flash/v6e-1p1d-2026-12-10   # commit 83e4c1cae1

git clone https://github.com/vllm-project/vllm.git /tmp/vllm
git -C /tmp/vllm checkout 4ba787ec99                                 # tag v0.33.0
git -C /tmp/vllm am /tmp/vllm-torchtpu/benchmarks/dsv41_tpu7x/patches/vllm-v0.33.0/*.patch

cd /tmp/vllm-torchtpu
gcloud auth configure-docker ${REGION}-docker.pkg.dev --quiet
./docker/build_image.sh -t "${IMAGE_URI}" --target dev -s /tmp/vllm
docker push "${IMAGE_URI}"
cd -
```

---

## Step 4: Stage the Model Checkpoint to GCS

Download `deepseek-ai/DeepSeek-V4.1-Flash` once and upload it to a GCS bucket in the same region as your cluster so all 16 TPU hosts can copy shards locally at regional bandwidth:

```shell
export WORK_DIR="/mnt/disks/dsv41_flash"
mkdir -p "${WORK_DIR}"

hf download deepseek-ai/DeepSeek-V4.1-Flash --local-dir "${WORK_DIR}/DeepSeek-V4.1-Flash"

gcloud storage buckets create "gs://${GCS_MODEL_BUCKET}" \
    --project="${PROJECT_ID}" --location="${REGION}" --uniform-bucket-level-access

gcloud storage cp -r "${WORK_DIR}/DeepSeek-V4.1-Flash" "gs://${GCS_MODEL_BUCKET}/"
```

The bucket must contain:

```text
gs://<YOUR_GCS_MODEL_BUCKET>/
└── DeepSeek-V4.1-Flash/
    ├── config.json
    ├── tokenizer.json
    ├── encoding/
    └── model-00001-of-00048.safetensors ... model-00048-of-00048.safetensors
```

---

## Step 5: Setup Kubernetes Configurations

1. Configure `kubectl` and create the namespace:

```shell
gcloud container clusters get-credentials ${CLUSTER_NAME} --location=${REGION} --project=${PROJECT_ID}
kubectl create namespace ${NAMESPACE}
```

2. Grant the namespace's `default` Kubernetes service account read access to the GCS model bucket:

```shell
PROJECT_NUMBER=$(gcloud projects describe ${PROJECT_ID} --format='value(projectNumber)')
MEMBER="principal://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${PROJECT_ID}.svc.id.goog/subject/ns/${NAMESPACE}/sa/default"
for ROLE in roles/storage.objectViewer roles/storage.legacyBucketReader; do
  gcloud storage buckets add-iam-policy-binding "gs://${GCS_MODEL_BUCKET}" --member="${MEMBER}" --role="${ROLE}"
done
```

---

## Step 6: Apply the 1P1D Server Manifest

> [!TIP]
> If the 1P1D server deployment from [README.md](./README.md) is already running and healthy in `${NAMESPACE}`, you can skip Steps 2 through 7 and proceed directly to Step 8.

From this recipe's directory (`inference/trillium/vLLM/vLLM-TorchTPU/DeepSeek-V4.1-Flash`), apply [deepseek_v41_flash-1p1d.yaml](./deepseek_v41_flash-1p1d.yaml) with your image registry and bucket substituted:

```shell
sed -e "s|<REGISTRY>|${IMAGE_REGISTRY}|g" \
    -e "s|<YOUR_GCS_MODEL_BUCKET>|${GCS_MODEL_BUCKET}|g" \
    deepseek_v41_flash-1p1d.yaml | kubectl apply -f -
```

The manifest creates:
- Two `LeaderWorkerSet`s (`vllm-dsv41-flash-prefill` and `vllm-dsv41-flash-decode`, 8 pods each, one per `ct6e-standard-4t` host). Each pod copies the 48 shards from GCS into `/dev/shm/DeepSeek-V4.1-Flash`, frees `*.safetensors` automatically once all 4 local ranks log `Memory statistics |`, and runs `TPU_MULTIHOST_BACKEND=mp` with Raiden Stage-3 KV transfer (`20L-CED` handoff).
- Head `ClusterIP` `Service`s for prefill (`:8400`) and decode (`:9800`).
- A proxy `Deployment` (`vllm-dsv41-flash-proxy`) and `Service` (`vllm-dsv41-flash-proxy-service:8000`) running `examples/disagg/toy_proxy_server.py` once both engines report HTTP 200 on `/health`.

Monitor pod startup:

```shell
kubectl get pods -n ${NAMESPACE} -w
```

Check the leader logs for each role:

```shell
kubectl logs -n ${NAMESPACE} vllm-dsv41-flash-prefill-0 -c vllm-torchtpu -f
kubectl logs -n ${NAMESPACE} vllm-dsv41-flash-decode-0 -c vllm-torchtpu -f
kubectl logs -n ${NAMESPACE} deployment/vllm-dsv41-flash-proxy -f
```

Typical cold start, measured from container start (image already pulled):
- **Checkpoint staging (every host):** ~5-6 minutes (`290-370 s` per host) to copy the 48 shards from regional GCS into `/dev/shm`, before `vllm serve` starts.
- **Prefill (`4x8`, 20L-CED):** ~6-7 minutes of server startup and XLA compilation (`363-425 s`), ~12 minutes in total.
- **Decode (`4x8`, 40L + Probabilistic DSpark `K=5`):** ~32-33 minutes of server startup and XLA compilation (`1,941-1,982 s`), ~38 minutes in total.

Once both engines are ready, each leader prints:

```text
INFO:     Application startup complete.
```

> [!NOTE]
> This manifest enables `VLLM_TPU_MOE_FP4_B11=1` (native v6e MXU `e4m3b11fnuz` MoE widening), which passed the full 1,319-sample GSM8K evaluation on `4x8` at **`0.9401 +/- 0.0065`** (`exact_match,flexible-extract`, `50/50` US states). If you require bit-exact `e4m3fn` greedy hashes (`0.9386 +/- 0.0066` GSM8K), set `VLLM_TPU_MOE_FP4_B11=0` in both `LeaderWorkerSet`s.

---

## Step 7: Interact with the Model (Optional)

1. Port-forward the proxy service to port `8000` on your local machine:

```shell
kubectl port-forward -n ${NAMESPACE} service/vllm-dsv41-flash-proxy-service 8000:8000
```

2. Run a `curl` request:

```shell
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "messages": [
            {"role": "user", "content": "Explain in three bullet points how Mixture-of-Experts routing works."}
        ],
        "max_tokens": 160,
        "temperature": 0.0
    }'
```

---

## Step 8: Run Serving Benchmarks (Real Codebase Data)

We evaluate the 1P1D pair across the same 8-cell matrix as [README.md](./README.md), replacing synthetic random tokens with **real Python codebase prompts** sliced from the `vllm-torchtpu` and `vllm` source trees inside the `--target dev` container image (`~12.5M` tokens across `3,167` filtered Python files) and sent through `/v1/chat/completions` (`temperature=1.0`, `thinking=false`, `max_tokens=512`, `ignore_eos=true`):

- **Shared 4K (`c16` through `c384`):** Each concurrency cell gets its own fresh disjoint `~3,260`-token codebase shared prefix (`0%` cross-cell prefix reuse) plus a unique `~755`-token code excerpt and code-review task (`~4,090-4,095` total prompt tokens, `512` output tokens).
- **Unique 4K (`c384`, `1,536` requests):** Every request gets a disjoint `~4,015`-token code excerpt (`~4,076` total prompt tokens, `0.0%` prefix cache hit).
- **Cold 64K (`c1`, `3` requests) and Cold 480K (`c1`, `3` requests):** Disjoint multi-file repository dumps clamped to exact token budgets (`65,491` and `491,343` mean prompt tokens, `512` output tokens).

> [!IMPORTANT]
> The corpus loader intentionally skips Python files containing literal special-token strings (`<｜...｜>`, `deepseek_image`, `place_holder`, `<|`), which `vllm`'s `DeepseekV41Tokenizer` rejects on text-only chat endpoints with HTTP 400. Warmup uses `VLLM_BENCH_DP_SIZE=1` and `TORCH_DEVICE_BACKEND_AUTOLOAD=0` on the CPU benchmark pod to pre-compile decode batch buckets (`c32/c128/c256/c384`) before timed cells.

Save the following manifest as `deepseek_v41_flash-benchmark-real.yaml`:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: dsv41-flash-bench-real
  namespace: vllm-dsv41-flash
spec:
  restartPolicy: Never
  enableServiceLinks: false
  containers:
  - name: vllm-bench
    image: <REGISTRY>/vllm-tpu:dsv41-v6e-1p1d
    command: ["/bin/bash", "-c"]
    args:
    - |
      set -euo pipefail
      export TORCH_DEVICE_BACKEND_AUTOLOAD=0
      export VLLM_BENCH_DP_SIZE=1
      export HF_HUB_OFFLINE=1
      export PYTHONUNBUFFERED=1
      # The --target dev image sets PYTHONPATH=/workspace/vllm-torchtpu/src:/workspace/vllm-torchtpu.
      # Its second entry lets the vLLM source tree (/workspace/vllm-torchtpu/vllm) shadow the
      # installed vllm package, which breaks `from vllm.benchmarks import serve` below.
      export PYTHONPATH=/workspace/vllm-torchtpu/src

      PROXY="http://vllm-dsv41-flash-proxy-service:8000"
      until curl -sf "${PROXY}/health"; do sleep 30 && echo 'Waiting for 1P1D proxy...'; done

      mkdir -p /tmp/tok
      gcloud storage cp \
        "gs://<YOUR_GCS_MODEL_BUCKET>/DeepSeek-V4.1-Flash/tokenizer.json" \
        "gs://<YOUR_GCS_MODEL_BUCKET>/DeepSeek-V4.1-Flash/tokenizer_config.json" \
        "gs://<YOUR_GCS_MODEL_BUCKET>/DeepSeek-V4.1-Flash/config.json" /tmp/tok/

      cat > /tmp/run_warmup.py <<'PYEOF'
      import argparse
      from vllm.benchmarks import serve as s
      p = argparse.ArgumentParser()
      s.add_cli_args(p)
      s.main(p.parse_args())
      PYEOF

      # Warm up decode compile buckets (c32/c128/c256/c384 + greedy) before timed cells
      for W in 32 128 256 384; do
        python3 /tmp/run_warmup.py --backend=vllm --host=vllm-dsv41-flash-proxy-service --port=8000 \
          --model=deepseek-ai/DeepSeek-V4.1-Flash --tokenizer=/tmp/tok --trust-remote-code \
          --dataset-name=random --random-prefix-len=0 --random-input-len=64 --random-output-len=16 \
          --random-range-ratio=0.0 --num-prompts=${W} --max-concurrency=${W} --request-rate=inf \
          --ignore-eos --seed=$((900 + W))
      done
      python3 /tmp/run_warmup.py --backend=vllm --host=vllm-dsv41-flash-proxy-service --port=8000 \
        --model=deepseek-ai/DeepSeek-V4.1-Flash --tokenizer=/tmp/tok --trust-remote-code \
        --dataset-name=random --random-prefix-len=0 --random-input-len=64 --random-output-len=8 \
        --random-range-ratio=0.0 --num-prompts=32 --max-concurrency=32 --request-rate=inf \
        --ignore-eos --temperature=0 --seed=998

      cat > /tmp/real_table_bench.py <<'PYEOF'
      import concurrent.futures as cf
      import json
      import math
      import pathlib
      import re
      import sys
      import time
      import urllib.error
      import urllib.request
      from tokenizers import Tokenizer

      PROXY = "http://vllm-dsv41-flash-proxy-service:8000"
      PREFILL = "http://vllm-dsv41-flash-prefill-service:8400"
      DECODE = "http://vllm-dsv41-flash-decode-service:9800"
      MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
      TOTAL_CHIPS = 64

      REVIEW_QUESTIONS = [
          "Perform a deep code review of the TPU speculative decoding and connector code above. Identify potential synchronization bugs, race conditions under async scheduling, and write concrete Python fixes with unit tests.",
          "Explain the exact data flow from draft proposal through rejection sampling and KV cache transfer in the code above. Provide a step-by-step execution trace and design an observability wrapper in Python.",
          "Design a comprehensive pytest unit test suite covering edge cases (padding rows, mixed greedy/sampled batches, empty chunks, and partial prefills) for the modules shown above. Write the full test file.",
          "Analyze HBM memory usage and tensor lifetime in the code above for batch sizes 16, 64, 128, and 384. Propose concrete memory optimizations with refactored Python code.",
          "Write a detailed engineering design doc and implementation for adding dynamic top-p filtering and per-request temperature histograms to the speculative verification pipeline shown above.",
          "Identify every possible EP-DP lockstep deadlock hazard in the code above and implement a static + runtime lockstep invariant checker in Python.",
          "Compare greedy vs probabilistic Markov draft sampling in the code above mathematically and programmatically. Implement a standalone CPU reference verifier that proves lossless distribution equivalence.",
          "Design and implement a fault-tolerant benchmarking harness in Python that detects silent acceptance regressions, KV transfer mismatches, and XLA recompilation spikes across multi-host TPU deployments.",
      ]


      def scrape_prom(url: str) -> tuple[dict, dict, dict]:
          totals, per_pos, per_eng_req = {}, {}, {}
          with urllib.request.urlopen(f"{url}/metrics", timeout=30) as r:
              for line in r.read().decode("utf-8", errors="replace").splitlines():
                  if not line or line.startswith("#"):
                      continue
                  parts = line.rsplit(None, 1)
                  if len(parts) != 2:
                      continue
                  k, v_str = parts
                  try:
                      val = float(v_str)
                  except ValueError:
                      continue
                  metric = k.split("{", 1)[0]
                  if metric in (
                      "vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts",
                      "vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_draft_tokens",
                      "vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens",
                      "vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits",
                      "vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries",
                      "vllm:num_preemptions_total", "vllm:num_preemptions",
                  ):
                      base = metric[:-6] if metric.endswith("_total") else metric
                      totals[base] = totals.get(base, 0.0) + val
                  elif metric.startswith("vllm:spec_decode_num_accepted_tokens_per_pos"):
                      m = re.search(r'position="(\d+)"', k)
                      if m:
                          pos = int(m.group(1))
                          per_pos[pos] = per_pos.get(pos, 0.0) + val
                  elif metric in ("vllm:request_success_total", "vllm:request_success"):
                      m = re.search(r'engine="([^"]+)"', k)
                      eng = m.group(1) if m else "all"
                      per_eng_req[eng] = per_eng_req.get(eng, 0.0) + val
          return totals, per_pos, per_eng_req


      def pct(vals: list[float], p: float) -> float | None:
          if not vals:
              return None
          s = sorted(vals)
          idx = (len(s) - 1) * (p / 100.0)
          lo = int(math.floor(idx))
          hi = min(len(s) - 1, int(math.ceil(idx)))
          return s[lo] + (s[hi] - s[lo]) * (idx - lo)


      def load_code_corpus_ids(tokenizer_json: str, target_tokens: int = 12_500_000):
          t0 = time.perf_counter()
          tok = Tokenizer.from_file(tokenizer_json)
          roots = [
              pathlib.Path("/workspace/vllm-torchtpu/src"),
              pathlib.Path("/workspace/vllm-torchtpu/benchmarks"),
              pathlib.Path("/workspace/vllm-torchtpu/vllm/vllm"),
              pathlib.Path("/workspace/vllm/vllm"),
              pathlib.Path("/workspace/vllm-torchtpu/tests"),
              pathlib.Path("/workspace/vllm-torchtpu/vllm/tests"),
              pathlib.Path("/workspace/vllm/tests"),
              pathlib.Path("/workspace/vllm-torchtpu/vllm/examples"),
              pathlib.Path("/workspace/vllm/examples"),
          ]
          seen: set[pathlib.Path] = set()
          all_ids: list[int] = []
          n_files = 0
          for root in roots:
              if not root.exists():
                  continue
              for p in sorted(root.rglob("*.py")):
                  if ".git" in p.parts or "__pycache__" in p.parts:
                      continue
                  rp = p.resolve()
                  if rp in seen:
                      continue
                  seen.add(rp)
                  try:
                      txt = p.read_text(encoding="utf-8", errors="replace")
                  except OSError:
                      continue
                  if not txt.strip():
                      continue
                  # Skip files containing literal special/image placeholder tokens
                  if "｜" in txt or "deepseek_image" in txt or "place_holder" in txt or "<|" in txt or "\x00" in txt:
                      continue
                  all_ids.extend(tok.encode(f"\n# FILE: {p.name}\n{txt}", add_special_tokens=False).ids)
                  n_files += 1
                  if len(all_ids) >= target_tokens:
                      break
              if len(all_ids) >= target_tokens:
                  break
          assert len(all_ids) >= 5_000_000, f"Codebase corpus too small: {len(all_ids)} tokens from {n_files} files"
          print(f"[REAL-TABLE] Loaded {len(all_ids):,} tokens from {n_files} Python files in {time.perf_counter() - t0:.2f}s", flush=True)
          return tok, all_ids


      def take_slice(all_ids: list[int], cursor: int, length: int) -> tuple[list[int], int]:
          n = len(all_ids)
          if cursor + length <= n:
              return all_ids[cursor : cursor + length], cursor + length
          rem = n - cursor
          out = all_ids[cursor:] + all_ids[: max(0, length - rem)]
          return out[:length], (cursor + length) % n


      def build_exact_long_prompt(tok, header: str, slice_ids: list[int], footer: str, target_toks: int) -> str:
          overhead = len(tok.encode(header + footer, add_special_tokens=False).ids) + 35
          want = max(target_toks - overhead, 1024)
          cur = slice_ids[:want]
          prompt = f"{header}{tok.decode(cur)}{footer}"
          actual = len(tok.encode(prompt, add_special_tokens=False).ids) + 35
          for _ in range(3):
              if actual <= target_toks + 256:
                  break
              trim = int(len(cur) * (target_toks / actual))
              cur = cur[: max(trim, 1024)]
              prompt = f"{header}{tok.decode(cur)}{footer}"
              actual = len(tok.encode(prompt, add_special_tokens=False).ids) + 35
          return prompt


      def make_chat_body(prompt: str) -> dict:
          assert "｜" not in prompt and "deepseek_image" not in prompt, "Special token leaked into prompt"
          return {
              "model": MODEL,
              "messages": [{"role": "user", "content": prompt}],
              "chat_template_kwargs": {"thinking": False, "reasoning_effort": "none"},
              "max_tokens": 512,
              "temperature": 1.0,
              "ignore_eos": True,
              "stream": True,
              "stream_options": {"include_usage": True},
          }


      def send_stream_chat(body: dict) -> dict:
          req = urllib.request.Request(
              f"{PROXY}/v1/chat/completions",
              data=json.dumps(body).encode("utf-8"),
              headers={"Content-Type": "application/json"},
          )
          t0 = time.perf_counter()
          first = last = None
          itls_ms: list[float] = []
          prompt_tokens = completion_tokens = chunk_toks = 0
          try:
              with urllib.request.urlopen(req, timeout=1800) as resp:
                  for raw in resp:
                      line = raw.decode("utf-8", errors="replace").strip()
                      if not line.startswith("data:"):
                          continue
                      payload = line[5:].strip()
                      if payload == "[DONE]":
                          break
                      try:
                          ev = json.loads(payload)
                      except json.JSONDecodeError:
                          continue
                      u = ev.get("usage")
                      if u:
                          prompt_tokens = int(u.get("prompt_tokens", prompt_tokens))
                          completion_tokens = int(u.get("completion_tokens", completion_tokens))
                      choices = ev.get("choices") or []
                      if choices:
                          delta = choices[0].get("delta") or {}
                          if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                              now = time.perf_counter()
                              if first is None:
                                  first = now
                              else:
                                  itls_ms.append((now - last) * 1000.0)
                              last = now
                              chunk_toks += 1
              t_end = time.perf_counter()
              if completion_tokens == 0:
                  completion_tokens = chunk_toks
              ttft_ms = (first - t0) * 1000.0 if first is not None else None
              tpot_ms = ((t_end - first) * 1000.0 / max(completion_tokens - 1, 1)) if (first is not None and completion_tokens > 1) else None
              return {"ok": True, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "itls_ms": itls_ms}
          except urllib.error.HTTPError as exc:
              body_txt = exc.read().decode("utf-8", errors="replace")[:300]
              return {"ok": False, "error": f"{exc!r} body={body_txt!r}"}
          except Exception as exc:
              return {"ok": False, "error": repr(exc)}


      def run_cell(name: str, bodies: list[dict], conc: int) -> int:
          pt0, _, pe0 = scrape_prom(PREFILL)
          dt0, dp0, de0 = scrape_prom(DECODE)
          t0 = time.perf_counter()
          with cf.ThreadPoolExecutor(max_workers=conc) as ex:
              outs = list(ex.map(send_stream_chat, bodies))
          wall_s = time.perf_counter() - t0
          pt1, _, pe1 = scrape_prom(PREFILL)
          dt1, dp1, de1 = scrape_prom(DECODE)

          def dp_stats(e0: dict, e1: dict) -> tuple[int, list[int]]:
              deltas = [int(round(e1.get(k, 0.0) - e0.get(k, 0.0))) for k in sorted(set(e0) | set(e1))]
              act = [v for v in deltas if v > 0]
              return len(act), ([min(act), max(act)] if act else [0, 0])

          p_dp_cnt, p_dp_mm = dp_stats(pe0, pe1)
          d_dp_cnt, d_dp_mm = dp_stats(de0, de1)
          ok_outs = [o for o in outs if o["ok"]]
          err_outs = [o for o in outs if not o["ok"]]
          tot_comp = sum(o["completion_tokens"] for o in ok_outs)
          tot_prompt = sum(o["prompt_tokens"] for o in ok_outs)
          ttfts = [o["ttft_ms"] for o in ok_outs if o["ttft_ms"] is not None]
          tpots = [o["tpot_ms"] for o in ok_outs if o["tpot_ms"] is not None]
          all_itls = [x for o in ok_outs for x in o["itls_ms"]]

          drafts = dt1.get("vllm:spec_decode_num_drafts", 0.0) - dt0.get("vllm:spec_decode_num_drafts", 0.0)
          draft_toks = dt1.get("vllm:spec_decode_num_draft_tokens", 0.0) - dt0.get("vllm:spec_decode_num_draft_tokens", 0.0)
          acc = dt1.get("vllm:spec_decode_num_accepted_tokens", 0.0) - dt0.get("vllm:spec_decode_num_accepted_tokens", 0.0)
          if draft_toks <= 0 and drafts > 0:
              draft_toks = drafts * 5.0
          tau = round(1.0 + acc / drafts, 4) if drafts > 0 else None
          acc_rate = round(acc / draft_toks, 4) if draft_toks > 0 else None
          per_pos = [round((dp1.get(k, 0.0) - dp0.get(k, 0.0)) / drafts, 4) for k in sorted(set(dp0) | set(dp1))] if drafts > 0 else []
          p_hits = pt1.get("vllm:prefix_cache_hits", 0.0) - pt0.get("vllm:prefix_cache_hits", 0.0)
          p_queries = pt1.get("vllm:prefix_cache_queries", 0.0) - pt0.get("vllm:prefix_cache_queries", 0.0)
          preempts = dt1.get("vllm:num_preemptions", 0.0) - dt0.get("vllm:num_preemptions", 0.0)
          out_tok_s = round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0
          print(
              f"[REAL-DSPARK] cell={name} ok={len(ok_outs)}/{len(bodies)} "
              f"tau={tau} acc={acc_rate} per_pos={per_pos} "
              f"out_tok/s={out_tok_s} ({round(out_tok_s / TOTAL_CHIPS, 2)}/c) "
              f"ttft_p50={round(pct(ttfts, 50), 2) if ttfts else None}ms "
              f"tpot_p50={round(pct(tpots, 50), 2) if tpots else None}ms "
              f"itl_p50/mean/p99={round(pct(all_itls, 50), 2) if all_itls else None}/"
              f"{round(sum(all_itls) / len(all_itls), 2) if all_itls else None}/"
              f"{round(pct(all_itls, 99), 2) if all_itls else None}ms "
              f"p_hit={round(p_hits / p_queries, 4) if p_queries > 0 else None} "
              f"dp_p={p_dp_cnt}:{p_dp_mm} dp_d={d_dp_cnt}:{d_dp_mm} pre={preempts} "
              f"mean_in/out={round(tot_prompt / max(len(ok_outs), 1), 1)}/{round(tot_comp / max(len(ok_outs), 1), 1)}",
              flush=True,
          )
          if err_outs:
              print(f"[REAL-DSPARK] errors ({len(err_outs)}): {[e['error'] for e in err_outs[:3]]}", flush=True)
          return len(err_outs)


      tok, all_ids = load_code_corpus_ids("/tmp/tok/tokenizer.json", target_tokens=12_500_000)
      cursor = 0
      total_errs = 0
      table_spec = [
          ("c16_n64", "shared4k", 16, 64),
          ("c64_n256", "shared4k", 64, 256),
          ("c128_n512", "shared4k", 128, 512),
          ("c256_n1024", "shared4k", 256, 1024),
          ("c384_n1536", "shared4k", 384, 1536),
          ("unique_c384_n1536", "unique4k", 384, 1536),
          ("cold64k_c1_n3", "cold64k", 1, 3),
          ("cold480k_c1_n3", "cold480k", 1, 3),
      ]
      for cell_idx, (tag, kind, conc, n_req) in enumerate(table_spec):
          t_build = time.perf_counter()
          bodies: list[dict] = []
          if kind == "shared4k":
              pref_ids, cursor = take_slice(all_ids, cursor, 3260)
              shared_prefix = tok.decode(pref_ids)
              for i in range(n_req):
                  suf_ids, cursor = take_slice(all_ids, cursor, 755)
                  q = REVIEW_QUESTIONS[(cell_idx * 17 + i) % len(REVIEW_QUESTIONS)]
                  prompt = (
                      f"Cell {tag} (seed={100 + cell_idx * 50}) shared codebase reference:\n"
                      f"```python\n{shared_prefix}\n```\n\n"
                      f"Request #{i} module excerpt:\n```python\n{tok.decode(suf_ids)}\n```\n\n"
                      f"Task ({tag}/{i}): {q}"
                  )
                  bodies.append(make_chat_body(prompt))
          elif kind == "unique4k":
              for i in range(n_req):
                  u_ids, cursor = take_slice(all_ids, cursor, 4015)
                  q = REVIEW_QUESTIONS[i % len(REVIEW_QUESTIONS)]
                  prompt = (
                      f"Unique 4K Request #{i} standalone codebase excerpt:\n"
                      f"```python\n{tok.decode(u_ids)}\n```\n\n"
                      f"Task (unique/{i}): {q}"
                  )
                  bodies.append(make_chat_body(prompt))
          else:
              target_toks = 65536 if kind == "cold64k" else 491520
              for i in range(n_req):
                  raw_ids, cursor = take_slice(all_ids, cursor, target_toks + 2048)
                  q = REVIEW_QUESTIONS[i % len(REVIEW_QUESTIONS)]
                  header = f"{tag} Request #{i} multi-file repository dump:\n```python\n"
                  footer = f"\n```\n\nTask ({tag}/{i}): {q}"
                  prompt = build_exact_long_prompt(tok, header, raw_ids, footer, target_toks)
                  bodies.append(make_chat_body(prompt))
          print(f"[REAL-TABLE] Built {len(bodies)} prompts for {tag} ({kind}, c={conc}) in {time.perf_counter() - t_build:.2f}s (cursor={cursor:,})", flush=True)
          total_errs += run_cell(f"real_{tag}", bodies, conc)
          del bodies
          time.sleep(2)
      sys.exit(1 if total_errs > 0 else 0)
      PYEOF

      python3 -u /tmp/real_table_bench.py
    resources:
      requests:
        cpu: "8"
        memory: "16Gi"
```

Apply it and follow the logs:

```shell
sed -e "s|<REGISTRY>|${IMAGE_REGISTRY}|g" \
    -e "s|<YOUR_GCS_MODEL_BUCKET>|${GCS_MODEL_BUCKET}|g" \
    deepseek_v41_flash-benchmark-real.yaml | kubectl apply -f -
kubectl logs -n ${NAMESPACE} dsv41-flash-bench-real -f
```

When complete, clean up the benchmark pod:

```shell
kubectl delete pod -n ${NAMESPACE} dsv41-flash-bench-real
```

---

### Benchmark Results

Measured on `1P(4x8) + 1D(4x8)` TPU v6e (**64 chips**, 16× `ct6e-standard-4t`), `max_model_len=524,288`, `gmu=0.85`, Probabilistic DSpark `K=5`, `VLLM_TPU_MOE_FP4_B11=1`, `VLLM_DSV41_ENGRAM_H2D_PREFIX=1`, using real Python codebase prompts (`T=1.0`, `thinking=false`, `max_tokens=512`, `ignore_eos=true`, fresh disjoint shared prefix per cell; **`4,934/4,934` requests completed**, `0` errors, `0` preemptions, `5,788/5,788` Raiden Stage-3 sends with `0` skipped):

| Workload (Real Codebase Prompts) | Concurrency | Requests | Output Throughput | Per Chip (`/64`) | Median TTFT | Median TPOT | ITL p50 / Mean / p99 | DSpark Acc (`tau`) | Prefix Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Shared 4K (`~3277+819` -> `512`) | 16 | 64 | **638.2 tok/s** | 9.97 | 1.24 s | 19.7 ms | `53.3 / 57.4 / 112.2 ms` | 36.20% (`2.81`) | 38.8% |
| Shared 4K (`~3277+819` -> `512`) | 64 | 256 | **2,407.0 tok/s** | 37.61 | 1.14 s | 21.7 ms | `61.5 / 64.7 / 101.0 ms` | 39.42% (`2.97`) | 67.9% |
| Shared 4K (`~3277+819` -> `512`) | 128 | 512 | **4,439.6 tok/s** | 69.37 | 1.17 s | 23.9 ms | `66.8 / 71.3 / 136.4 ms` | 39.58% (`2.98`) | 72.7% |
| Shared 4K (`~3277+819` -> `512`) | 256 | 1,024 | **6,887.5 tok/s** | 107.62 | 1.31 s | 25.8 ms | `69.9 / 79.5 / 158.1 ms` | 39.93% (`3.00`) | 75.0% |
| Shared 4K (`~3277+819` -> `512`) | 384 | 1,536 | **7,609.5 tok/s** | 118.90 | 1.51 s | 37.0 ms | `79.6 / 110.2 / 1,314.8 ms` | 38.57% (`2.93`) | 75.8% |
| Unique 4K (`~4076` -> `512`) | 384 | 1,536 | **9,186.2 tok/s** | **143.53** | 2.12 s | 30.4 ms | `80.2 / 91.2 / 267.9 ms` | 39.18% (`2.96`) | 0.0% |
| Cold 64K (`65,491` -> `512`) | 1 | 3 | - | - | **15.03 s** | 12.8 ms | `35.7 / 35.6 / 36.9 ms` | 37.43% (`2.87`) | 0.0% |
| Cold 480K (`491,343` -> `512`) | 1 | 3 | - | - | **117.26 s** | 14.2 ms | `36.3 / 36.2 / 38.4 ms` | 29.55% (`2.48`) | 0.0% |

> [!NOTE]
> For synthetic random-token baseline comparisons (`vllm bench serve --dataset-name random`, `5,751.4 tok/s` at `Unique 4K c=384` across 3 boots), see [README.md](./README.md).

Example output (`real_table_bench.py`):

```text
[REAL-TABLE] Loaded 12,500,541 tokens from 3167 Python files in 13.71s
[REAL-TABLE] Built 512 prompts for c128_n512 (shared4k, c=128) in 0.05s (cursor=637,940)
[REAL-DSPARK] cell=real_c128_n512 ok=512/512 tau=2.979 acc=0.3958 per_pos=[0.7541, 0.5209, 0.3411, 0.2216, 0.1413] out_tok/s=4439.61 (69.37/c) ttft_p50=1172.21ms tpot_p50=23.9ms itl_p50/mean/p99=66.75/71.34/136.45ms p_hit=0.7268 dp_p=32:[16, 16] dp_d=32:[15, 17] pre=0.0 mean_in/out=4091.1/512.0
[REAL-TABLE] Built 1536 prompts for unique_c384_n1536 (unique4k, c=384) in 0.70s (cursor=8,744,300)
[REAL-DSPARK] cell=real_unique_c384_n1536 ok=1536/1536 tau=2.9589 acc=0.3918 per_pos=[0.7413, 0.5122, 0.3396, 0.222, 0.1439] out_tok/s=9186.18 (143.53/c) ttft_p50=2118.36ms tpot_p50=30.4ms itl_p50/mean/p99=80.18/91.18/267.93ms p_hit=0.0 dp_p=32:[45, 52] dp_d=32:[46, 50] pre=0.0 mean_in/out=4075.9/512.0
[REAL-TABLE] Built 3 prompts for cold64k_c1_n3 (cold64k, c=1) in 0.29s (cursor=8,947,052)
[REAL-DSPARK] cell=real_cold64k_c1_n3 ok=3/3 tau=2.8715 acc=0.3743 per_pos=[0.7207, 0.4842, 0.3222, 0.2067, 0.1378] out_tok/s=23.92 (0.37/c) ttft_p50=15028.68ms tpot_p50=12.8ms itl_p50/mean/p99=35.7/35.59/36.91ms p_hit=0.0 dp_p=3:[1, 1] dp_d=3:[1, 1] pre=0.0 mean_in/out=65490.7/512.0
[REAL-TABLE] Built 3 prompts for cold480k_c1_n3 (cold480k, c=1) in 2.27s (cursor=10,427,756)
[REAL-DSPARK] cell=real_cold480k_c1_n3 ok=3/3 tau=2.4774 acc=0.2955 per_pos=[0.6532, 0.4097, 0.2097, 0.1274, 0.0774] out_tok/s=4.11 (0.06/c) ttft_p50=117256.9ms tpot_p50=14.22ms itl_p50/mean/p99=36.32/36.19/38.42ms p_hit=0.0 dp_p=3:[1, 1] dp_d=3:[1, 1] pre=0.0 mean_in/out=491342.7/512.0
```

---

## Step 9: Cleanup

1. Delete the deployment:

```shell
kubectl delete namespace ${NAMESPACE}
```

2. (Optional) Delete the TPU node pools:

```shell
for POOL in ${PREFILL_NODEPOOL} ${DECODE_NODEPOOL}; do
  gcloud container node-pools delete ${POOL} \
      --cluster=${CLUSTER_NAME} \
      --location=${REGION} \
      --project=${PROJECT_ID}
done
```
