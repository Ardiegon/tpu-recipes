# Serve DeepSeek-V4.1-Flash with vLLM (TorchTPU) on Trillium TPU (Disaggregated 1P1D)

In this guide, we show how to serve DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash`, 522B total / 384 routed MXFP4 experts + FP8 shared expert, Multi-head Latent Attention, host-offloaded Engram tables, 3-layer DSpark MTP) with vLLM using the **TorchTPU** backend on Trillium (TPU v6e) using GKE, and benchmark it on **synthetic random-token prompts** with `vllm bench serve`.

We deploy it as a disaggregated prefill/decode pair (**1P1D**) across two multi-host **ct6e-standard-4t** node pools (`4x8` topology each: 16 hosts, 64 TPU v6e chips in total) using Kubernetes **LeaderWorkerSet**, with **Data Parallelism (DP) size of 32**, **Expert Parallelism (EP) size of 32**, and **Tensor Parallelism (TP) size of 1** per role, **20-layer CED Prefill**, **Raiden Stage-3 KV transfer** between the roles, **Probabilistic DSpark** (`K=5`) speculative decoding on the decode role, and a `toy_proxy_server.py` front-end proxy.

## Available Benchmark Recipes

Both recipes share the exact same 1P1D server deployment ([deepseek_v41_flash-1p1d.yaml](./deepseek_v41_flash-1p1d.yaml)) and pinned container image, and differ only in the Step 8 benchmark dataset:

| Recipe | Prompt Dataset | Benchmark Client | Guide |
| :---- | :---- | :---- | :---- |
| **Random-Data Benchmark** (this guide) | Synthetic random tokens (`--dataset-name random`, `12.3-17.2%` DSpark acceptance) | `vllm bench serve` | [README.md](./README.md) |
| **Real-Data Benchmark** | Real Python codebase prompts (`/v1/chat/completions`, `29.6-39.9%` DSpark acceptance) | Streaming `/v1/chat/completions` client | [README-real-data.md](./README-real-data.md) |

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

Check out `vllm-torchtpu` at tag `dsv41-flash/v6e-1p1d-2026-12-10` (`83e4c1cae1`), check out `vllm` at `v0.33.0` (`4ba787ec99`), apply the 4 DeepSeek-V4.1 patches tracked in `vllm-torchtpu`, and build the `--target dev` image (which includes `gcc`, `gcloud`, and all pinned TorchTPU/Raiden runtime wheels from `pyproject.toml`):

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

## Step 8: Run Serving Benchmarks (Random Data)

We evaluate the 1P1D pair with `vllm bench serve` (`--dataset-name=random`) across the 8-cell suite: Shared 4K (`--random-prefix-len=3277 --random-input-len=819`, total `4,096` input / `512` output, `c16` through `c384`), Unique 4K (`c384`, `0%` prefix hit), Cold 64K (`65,536` / `512`), and Cold 480K (`491,520` / `512`).

> [!IMPORTANT]
> Always set `VLLM_BENCH_DP_SIZE=1` when targeting the proxy so `toy_proxy_server.py` balances all 32 prefill and 32 decode DP ranks (patch `0002` defaults `VLLM_BENCH_DP_SIZE=8`), and set `TORCH_DEVICE_BACKEND_AUTOLOAD=0` on CPU benchmark pods. In vLLM `v0.33.0`, `RandomDataset` computes `total_input = random_prefix_len + random_input_len`, so shared 4K uses `3277 + 819 = 4096`. For realistic DSpark speculative decoding throughput (`36-40%` acceptance vs `12.3-17.2%` on random tokens), see [README-real-data.md](./README-real-data.md).

Save the following manifest as `deepseek_v41_flash-benchmark-random.yaml`:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: dsv41-flash-bench-random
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

      cat > /tmp/run_bench.py <<'PYEOF'
      import argparse
      from vllm.benchmarks import serve as s
      p = argparse.ArgumentParser()
      s.add_cli_args(p)
      s.main(p.parse_args())
      PYEOF

      # Warm up decode compile buckets (c32/c128/c256/c384 + greedy) before timed cells
      for W in 32 128 256 384; do
        python3 /tmp/run_bench.py --backend=vllm --host=vllm-dsv41-flash-proxy-service --port=8000 \
          --model=deepseek-ai/DeepSeek-V4.1-Flash --tokenizer=/tmp/tok --trust-remote-code \
          --dataset-name=random --random-prefix-len=0 --random-input-len=64 --random-output-len=16 \
          --random-range-ratio=0.0 --num-prompts=${W} --max-concurrency=${W} --request-rate=inf \
          --ignore-eos --seed=$((900 + W))
      done
      python3 /tmp/run_bench.py --backend=vllm --host=vllm-dsv41-flash-proxy-service --port=8000 \
        --model=deepseek-ai/DeepSeek-V4.1-Flash --tokenizer=/tmp/tok --trust-remote-code \
        --dataset-name=random --random-prefix-len=0 --random-input-len=64 --random-output-len=8 \
        --random-range-ratio=0.0 --num-prompts=32 --max-concurrency=32 --request-rate=inf \
        --ignore-eos --temperature=0 --seed=998

      # Shared 4K (3277 prefix + 819 unique = 4096 in, 512 out)
      for SPEC in "16:64:100" "64:256:150" "128:512:200" "256:1024:300" "384:1536:350"; do
        IFS=: read -r C N SEED <<< "${SPEC}"
        echo "=== Shared 4K c=${C} n=${N} ==="
        python3 /tmp/run_bench.py --backend=vllm --host=vllm-dsv41-flash-proxy-service --port=8000 \
          --model=deepseek-ai/DeepSeek-V4.1-Flash --tokenizer=/tmp/tok --trust-remote-code \
          --dataset-name=random --random-prefix-len=3277 --random-input-len=819 --random-output-len=512 \
          --random-range-ratio=0.0 --num-prompts=${N} --max-concurrency=${C} --request-rate=inf \
          --ignore-eos --percentile-metrics=ttft,tpot,itl,e2el --seed=${SEED}
      done

      # Unique 4K c=384 (0 prefix + 4096 unique, 512 out)
      echo "=== Unique 4K c=384 n=1536 ==="
      python3 /tmp/run_bench.py --backend=vllm --host=vllm-dsv41-flash-proxy-service --port=8000 \
        --model=deepseek-ai/DeepSeek-V4.1-Flash --tokenizer=/tmp/tok --trust-remote-code \
        --dataset-name=random --random-prefix-len=0 --random-input-len=4096 --random-output-len=512 \
        --random-range-ratio=0.0 --num-prompts=1536 --max-concurrency=384 --request-rate=inf \
        --ignore-eos --percentile-metrics=ttft,tpot,itl,e2el --seed=400

      # Cold 64K and Cold 480K (c=1, n=3)
      for SPEC in "65536:500" "491520:600"; do
        IFS=: read -r ILEN SEED <<< "${SPEC}"
        echo "=== Cold ${ILEN} c=1 n=3 ==="
        python3 /tmp/run_bench.py --backend=vllm --host=vllm-dsv41-flash-proxy-service --port=8000 \
          --model=deepseek-ai/DeepSeek-V4.1-Flash --tokenizer=/tmp/tok --trust-remote-code \
          --dataset-name=random --random-prefix-len=0 --random-input-len=${ILEN} --random-output-len=512 \
          --random-range-ratio=0.0 --num-prompts=3 --max-concurrency=1 --request-rate=inf \
          --ignore-eos --percentile-metrics=ttft,tpot,itl,e2el --seed=${SEED}
      done
    resources:
      requests:
        cpu: "8"
        memory: "16Gi"
```

Apply it and follow the logs:

```shell
sed -e "s|<REGISTRY>|${IMAGE_REGISTRY}|g" \
    -e "s|<YOUR_GCS_MODEL_BUCKET>|${GCS_MODEL_BUCKET}|g" \
    deepseek_v41_flash-benchmark-random.yaml | kubectl apply -f -
kubectl logs -n ${NAMESPACE} dsv41-flash-bench-random -f
```

When complete, clean up the benchmark pod:

```shell
kubectl delete pod -n ${NAMESPACE} dsv41-flash-bench-random
```

---

### Benchmark Results

Measured across **3 independent full boots** on `1P(4x8) + 1D(4x8)` TPU v6e (**64 chips**, 16× `ct6e-standard-4t`), `max_model_len=524,288`, `gmu=0.85`, Probabilistic DSpark `K=5`, `VLLM_TPU_MOE_FP4_B11=1`, `VLLM_DSV41_ENGRAM_H2D_PREFIX=1` (`0` errors, `0` preemptions, and `6,812/6,812` Raiden Stage-3 sends with `0` skipped across all 3 boots):

| Workload (Synthetic Random Tokens) | Concurrency | Requests | Output Throughput (Mean `[min..max]`) | Per Chip (`/64`) | Median TTFT | Median TPOT | ITL p50 / Mean / p99 | Prefix Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Shared 4K (`3277+819` -> `512`) | 16 | 64 | **396.8 tok/s** `[390.5..404.8]` | 6.20 | 1.21 s | 34.1 ms | `50.8 / 53.6 / 101.7 ms` | 38.7% |
| Shared 4K (`3277+819` -> `512`) | 64 | 256 | **1,479.7 tok/s** `[1,447.3..1,496.1]` | 23.12 | 1.11 s | 36.7 ms | `61.5 / 63.7 / 90.6 ms` | 67.7% |
| Shared 4K (`3277+819` -> `512`) | 128 | 512 | **2,583.9 tok/s** `[2,459.9..2,699.3]` | 40.37 | 1.15 s | 39.3 ms | `67.9 / 72.9 / 113.1 ms` | 72.6% |
| Shared 4K (`3277+819` -> `512`) | 256 | 1,024 | **4,598.4 tok/s** `[4,540.7..4,660.6]` | 71.85 | 1.19 s | 45.7 ms | `70.8 / 75.4 / 138.0 ms` | 75.0% |
| Shared 4K (`3277+819` -> `512`) | 384 | 1,536 | **5,301.2 tok/s** `[5,226.2..5,409.2]` | 82.83 | 1.27 s | 59.3 ms | `82.1 / 94.5 / 244.8 ms` | 75.8% |
| Unique 4K (`4096` -> `512`) | 384 | 1,536 | **5,751.4 tok/s** `[5,520.1..5,926.4]` | **89.87** | 1.99 s | 51.0 ms | `81.8 / 91.1 / 186.5 ms` | 0.0% |
| Cold 64K (`65,536` -> `512`) | 1 | 3 | - | - | **14.99 s** `[14.95..15.07]` | 27.2 ms | `34.9 / 34.8 / 36.0 ms` | 0.0% |
| Cold 480K (`491,520` -> `512`) | 1 | 3 | - | - | **116.92 s** `[116.60..117.50]` | 20.4 ms | `36.2 / 36.1 / 37.6 ms` | 0.0% |

> [!NOTE]
> Uniform random tokens are out-of-distribution for the DSpark drafter (`12.3-17.2%` acceptance). On real Python codebase prompts (see [README-real-data.md](./README-real-data.md)), DSpark acceptance rises to `36.2-39.9%` (`tau = 2.81-3.00`) at 4K context and `Unique 4K c=384` output throughput increases to **9,186.2 tok/s** (`143.53 tok/s/chip`).

Example output (`Unique 4K`, `concurrency=384`):

```text
============ Serving Benchmark Result ============
Successful requests:                     1536
Failed requests:                         0
Maximum request concurrency:             384
Benchmark duration (s):                  132.70
Total input tokens:                      6291456
Total generated tokens:                  786432
Request throughput (req/s):              11.58
Output token throughput (tok/s):         5926.41
Peak output token throughput (tok/s):    9182.95
Peak concurrent requests:                415.00
Total token throughput (tok/s):          53337.70
---------------Time to First Token----------------
Mean TTFT (ms):                          3517.52
Median TTFT (ms):                        2024.19
P99 TTFT (ms):                           13165.99
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          50.88
Median TPOT (ms):                        50.89
P99 TPOT (ms):                           75.74
---------------Inter-token Latency----------------
Mean ITL (ms):                           91.36
Median ITL (ms):                         81.86
P99 ITL (ms):                            168.77
----------------End-to-end Latency----------------
Mean E2EL (ms):                          29519.20
Median E2EL (ms):                        29017.94
P99 E2EL (ms):                           46954.43
==================================================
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
