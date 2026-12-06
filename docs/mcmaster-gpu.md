# Training the LSTM on McMaster's GPU server

The DeepLog LSTM is trained on `grace.cas.mcmaster.ca` (4x H100, plain SSH, no job
scheduler). You start the pipeline, disconnect, and copy the results back later.

Local commands are PowerShell on your laptop; server commands are bash. Replace
`<macid>` with your MacID. Off campus you may need the McMaster VPN to reach the server.

## One-time setup

1. Connect:

   ```powershell
   ssh <macid>@grace.cas.mcmaster.ca
   ```

2. Install Miniconda on the server (per the university guide), then log out and back in:

   ```bash
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh
   ~/miniconda3/bin/conda init bash
   ```

   Newer conda asks you to accept Anaconda's channel terms before creating an environment;
   run the `conda tos accept ...` commands it prints.

3. Get the code onto the server. Do not upload `data/` or `.venv/` (they are large;
   the setup script downloads the data on the server). Either:

   - **git clone** (if you have GitHub access on the server):

     ```bash
     git clone https://github.com/Aditya-Tripuraneni/ml-log-anomaly-hdfs.git
     cd ml-log-anomaly-hdfs
     git checkout model/lstm
     ```

   - **or upload a zip** of the tracked files from your laptop (run in the local repo root):

     ```powershell
     git archive --format=zip -o repo.zip HEAD
     scp repo.zip <macid>@grace.cas.mcmaster.ca:~/
     ```

     then on the server: `unzip repo.zip -d ml-log-anomaly-hdfs && cd ml-log-anomaly-hdfs`.
     (`git archive` only includes committed files, so commit first.)

4. Create the environment, install CUDA PyTorch, and download the data:

   ```bash
   bash scripts/mcmaster/setup.sh
   ```

   It ends by printing the GPU name, and fails if CUDA is not available. If that
   happens, check the CUDA version in `nvidia-smi` and rerun with the matching wheel,
   e.g. `TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/mcmaster/setup.sh`.

## Launching an unattended run

From the repo root on the server:

```bash
tmux new -s lstm
mkdir -p logs
nohup bash scripts/mcmaster/run_all.sh > logs/nohup.out 2>&1 &
```

Detach from tmux with `Ctrl+B`, then `D`, and close your laptop. `nohup` keeps the
job running even if the SSH connection or the tmux session dies; tmux just gives
you a convenient place to come back to (`tmux attach -t lstm`).

The pipeline runs: tests, hyperparameter tuning, final model, cross-validation,
confidence intervals.

## Checking progress

```bash
tail -f logs/run_all.log     # step start/end times (Ctrl+C to stop watching)
tail -f logs/tune.log        # output of the current step
cat logs/DONE                # exists when everything finished
cat logs/FAILED              # names the step that failed
nvidia-smi                   # GPU usage
```

## Resuming after a failure

Fix the problem (see `logs/<step>.log`) and rerun the same `nohup` command. Tuning
skips configurations that already finished. To skip completed steps entirely, start
at a later one (`tests`, `tune`, `final`, `cv`, `ci`):

```bash
START_AT=cv nohup bash scripts/mcmaster/run_all.sh > logs/nohup.out 2>&1 &
```

## Copying results back

From the local repo root in PowerShell:

```powershell
$srv = "<macid>@grace.cas.mcmaster.ca:~/ml-log-anomaly-hdfs"
New-Item -ItemType Directory -Force results/metrics, results/scores, results/figures | Out-Null
scp "${srv}/results/metrics/*.json" results/metrics/
scp "${srv}/results/scores/*.npz"   results/scores/
scp "${srv}/results/figures/*.png"  results/figures/
scp -r "${srv}/logs" .
```

Then review and commit locally yourself. `logs/` is git-ignored; `results/scores/*.npz`
is committed so teammates can run McNemar's tests on the same predictions.

## GPU etiquette

The server is shared with other students. `run_all.sh` uses a single GPU (the one
with the least memory in use, or whatever `CUDA_VISIBLE_DEVICES` you set). Do not
start several runs at once, and check `nvidia-smi` before launching.
