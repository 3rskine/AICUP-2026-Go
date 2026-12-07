# T-010 Remote Runbook

Run these commands in PowerShell after the bundle has been rebuilt. The PM must replace the remote login and provide verified checkpoint URL/SHA values before launch.

```powershell
$Remote = 'USER@RTX3060_HOST'
$Bundle = 'C:\Users\user\Desktop\goteam-t011\members\3rskine\data\T-010-t2-hsl-finetune\t011_bundle.tar.gz'
$LocalResults = 'C:\Users\user\Desktop\goteam-t011\members\3rskine\results\T-010-t2-hsl-finetune\remote'
```

## 1. Copy the bundle (one SCP)

```powershell
scp $Bundle "$($Remote):~/aicup/t011_bundle.tar.gz"
```

## 2. Extract and launch (one SSH)

Supply verified values for `KATAGO_CKPT_URL` and `KATAGO_CKPT_SHA256` first. The current handoff intentionally stops when either is absent.

```powershell
ssh $Remote "mkdir -p ~/aicup/t011 && tar -xzf ~/aicup/t011_bundle.tar.gz -C ~/aicup/t011 && cd ~/aicup/t011 && export KATAGO_CKPT_URL='<verified-official-url>' KATAGO_CKPT_SHA256='<verified-64-char-sha256>' && tmux new -d -s t011 'bash run_remote.sh'"
```

The command requested by the ticket, once extracted, is `tmux new -d -s t011 'bash run_remote.sh'`.

## 3. Check status (one SSH per check)

```powershell
ssh $Remote 'cat ~/aicup/t011/status.json; test ! -f ~/aicup/t011/DONE || cat ~/aicup/t011/DONE; test ! -f ~/aicup/t011/FAILED || cat ~/aicup/t011/FAILED'
```

## 4. Collect outputs (one SCP; no weights)

```powershell
New-Item -ItemType Directory -Force -Path $LocalResults | Out-Null
scp -r "$($Remote):~/aicup/t011/contract" "$($Remote):~/aicup/t011/logs" "$($Remote):~/aicup/t011/scores" $LocalResults
```

The bundle omits answer files. It includes the question-size metadata and only the fold assignment file needed by the preparation script. GPU scoring cannot proceed until the approved `score_t2_gpu.py` is supplied; it was absent from this checkout when the bundle recipe was prepared.
