# Cloud setup on RunPod

This guide walks through running headless simulations on a RunPod GPU pod, watching runs live in Chrome via Rerun, and preparing the pod for **SmolVLA** (`lerobot[smolvla]`).

Check the current price on RunPod before creating a volume or starting a pod. Stop the pod when you finish each session.

---

## 1. Once: create a network volume

1. Open RunPod → **Storage** → **New Network Volume**.
2. Pick a region that has the GPU you want (for example, an RTX 4090, L4, or RTX A4000 — 16–24 GB VRAM is plenty for both headless rendering and **SmolVLA** fine-tuning).
3. Set the size to **30 GB** (enough for the repository, Python environment, SmolVLA weights, 50-episode dataset, and fine-tuning checkpoints).
4. Create the volume. It mounts at `/workspace` on every pod you attach it to, so your files survive pod restarts.

---

## 2. Once: add a read-only GitHub deploy key and clone

Start a pod attached to your network volume (see Step 3), open its terminal, and create an SSH key stored on `/workspace`:

```bash
mkdir -p /workspace/.ssh
ssh-keygen -t ed25519 -f /workspace/.ssh/deploy_key -N ""
cat /workspace/.ssh/deploy_key.pub
```

Add that printed public key to your GitHub repository under **Settings → Deploy keys → Add deploy key** and leave **Allow write access** unchecked (read-only).

Clone the repository onto `/workspace`:

```bash
GIT_SSH_COMMAND="ssh -i /workspace/.ssh/deploy_key -o IdentitiesOnly=yes" \
  git clone <your-repo-ssh-url> /workspace/robot_agent
```

Save the SSH command inside the repo's local git config so `git pull` uses the key automatically after restarts:

```bash
cd /workspace/robot_agent
git config core.sshCommand "ssh -i /workspace/.ssh/deploy_key -o IdentitiesOnly=yes"
```

---

## 3. Each session: start a pod

1. Open RunPod → **Pods** → **Deploy** and attach your network volume.
2. Choose a PyTorch Ubuntu + CUDA template.
   - A small GPU (e.g., RTX A4000 or L4) is enough for simulation, Rerun streaming, and **SmolVLA** training/evaluation.
3. Under **Environment Variables**, add:

```text
NVIDIA_DRIVER_CAPABILITIES=all
```

4. Under **Expose HTTP Ports**, expose both ports:

```text
9090, 9876
```

   - Port `9090` serves the Rerun web viewer UI.
   - Port `9876` serves the Rerun gRPC-web data stream over HTTPS.
   - `run-task --rerun` automatically detects `RUNPOD_POD_ID` and prints the exact clickable link connecting the two ports.

5. Deploy the pod.

---

## 4. Each session: connect and run setup

Connect using the RunPod web terminal (or SSH), then run:

```bash
bash /workspace/robot_agent/scripts/setup_pod.sh
```

This script is safe to run after every restart. It checks EGL libraries, reuses `uv` caches on `/workspace`, pulls the latest commits, syncs the environment, and runs `uv run check-render`.

---

## 5. Run and watch live in Chrome

First verify the test suite passes on the pod:

```bash
cd /workspace/robot_agent
export MUJOCO_GL=egl
uv run pytest
```

Then start a live episode streamed to Rerun:

```bash
uv run run-task --task order_packing --seed 3 --leader teacher --rerun
```

Open the **full link** printed by `run-task --rerun` in Chrome (it points port `9090` at the port `9876` data stream):

```text
https://<your-pod-id>-9090.proxy.runpod.net/?url=rerun%2Bhttps%3A%2F%2F<your-pod-id>-9876.proxy.runpod.net%2Fproxy
```

You will see the `scene` and `wrist` cameras, all six joint positions and commands, the live score, and the teacher's phase updating in real time.

---

## 6. Save a run (only when wanted)

Runs save nothing by default. To record a run to a `.rrd` file for offline playback, pass `--save`:

```bash
uv run run-task --task order_packing --seed 3 --leader teacher --save outputs/runs/order_packing_seed3.rrd
```

Download the `.rrd` file using RunPod's file browser or `scp`, then open it on your laptop (after `uv sync --extra sim --extra dev --extra viz` on the laptop):

```bash
uv run rerun order_packing_seed3.rrd
```

---

## 7. Run pretrained SmolVLA and DeepSeek live (zero-shot)

`setup_pod.sh` installs the `vla` extra (`lerobot[smolvla]`) and caches Hugging Face weights on `/workspace/.cache/huggingface` so `lerobot/smolvla_base` (~1.2 GB VRAM in `bf16`) downloads only once.

**SmolVLA alone (zero-shot):**

```bash
uv run run-task --task order_packing --seed 3 --leader smolvla --rerun
```

**DeepSeek API (System 2) + SmolVLA (System 1):**

Set your DeepSeek API key in the pod shell (never commit it to git):

```bash
export DEEPSEEK_API_KEY="sk-..."
uv run run-task --task order_packing --seed 3 --leader deepseek_smolvla --rerun
```

Open the printed Rerun link in Chrome to watch DeepSeek's subtask plan (`status/phase`) and SmolVLA's 30 Hz arm control live.

## 8. Fine-tune SmolVLA (memory & compute optimized)

When you are ready to fine-tune SmolVLA on teacher demonstrations on a single 16–24 GB GPU, use the `lerobot 0.7.0` flags matching `configs/vla/smolvla.yaml`:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run lerobot-train \
  --policy.path=Harrysunshine/so101-smolvla-sim-real-10task \
  --dataset.repo_id=local/so101_order_packing \
  --dataset.root=/workspace/demos/order_packing/dataset \
  --rename_map='{"observation.images.scene": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.push_to_hub=false \
  --accelerator.mixed_precision=bf16 \
  --batch_size=16 \
  --steps=5000 \
  --save_freq=5000 \
  --output_dir=/workspace/checkpoints/smolvla_order_packing
```

Then evaluate your trained checkpoint directly through `run-task`:

```bash
uv run run-task --task order_packing --seed 10000 --leader deepseek_smolvla \
  --smolvla-model /workspace/checkpoints/smolvla_order_packing/checkpoints/last/pretrained_model \
  --project-chunks --save-figures /workspace/robot_agent/outputs/figures --rerun
```

---

## 9. Stop the pod

When finished, click **Stop** (not Terminate) in RunPod. Your `/workspace` volume keeps the repo, `uv` cache, and checkpoints for a small storage fee while GPU billing stops.

---

## 10. Troubleshooting

- **EGL error (`Unable to initialize EGL` or `libEGL` missing):**
  - Confirm `NVIDIA_DRIVER_CAPABILITIES=all` is set in the pod environment variables (restart the pod if you just added it).
  - Run `uv run check-render --gl egl` to test GPU rendering directly.
- **Slow CPU fallback (if no GPU graphics context is available):**
  - Run `uv run check-render --gl osmesa` or `uv run run-task ... --gl osmesa`.
- **Rerun link does not load or shows no data in Chrome:**
  - Verify **both** ports `9090` and `9876` are listed under **Expose HTTP Ports** in the pod settings.
  - Open the full URL printed by `run-task --rerun` (including `?url=...`), not just the bare `-9090` URL.
