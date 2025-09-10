<#!
Automates:
 1. SSH key creation (ed25519) if missing
 2. ssh-agent start + key add
 3. ~/.ssh/config github.com block
 4. (Optional) GitHub repo creation via gh CLI
 5. Commit pending changes
 6. Create/align main branch
 7. Push branches + tag v5.0
User still must: add printed public key to GitHub (one‑time) & authorize repo creation if gh not installed.
#>
[CmdletBinding()]
param(
    [string]$GitHubUser = 'mirzaanaswahid',
    [string]$RepoName   = 'project_montreal_v5.0_prob_map',
    [switch]$SkipRepoCreate,          # Skip gh repo create even if gh exists
    [switch]$ForceNewKey,             # Regenerate SSH key
    [switch]$NoTag                    # Skip v5.0 tag
)

function Write-Step($msg){ Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Write-Warn($msg){ Write-Host "[WARN] $msg" -ForegroundColor Yellow }
function Write-Err($msg){ Write-Host "[ERR ] $msg" -ForegroundColor Red }

$ErrorActionPreference = 'Stop'

# 1. Ensure in project root (script directory)
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Path)
Write-Step "Working directory: $(Get-Location)"

# 2. Git presence
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Err 'git not found in PATH. Install Git for Windows first.'; exit 1 }
Write-Host (git --version)

# 3. SSH key setup
$sshDir = Join-Path $env:USERPROFILE '.ssh'
if (-not (Test-Path $sshDir)) { New-Item -ItemType Directory -Path $sshDir | Out-Null }
$keyPath = Join-Path $sshDir 'id_ed25519'
$email = "$GitHubUser@users.noreply.github.com"
if ($ForceNewKey -and (Test-Path $keyPath)) { Remove-Item $keyPath, "$keyPath.pub" -Force }
if (-not (Test-Path $keyPath)) {
    Write-Step 'Generating ed25519 SSH key'
    ssh-keygen -t ed25519 -C $email -f $keyPath -N '' | Out-Null
} else {
    Write-Step 'SSH key already exists (use -ForceNewKey to regenerate)'
}

# 4. ssh-agent service
Write-Step 'Ensuring ssh-agent running'
try { Set-Service ssh-agent -StartupType Automatic -ErrorAction SilentlyContinue } catch {}
try { if ((Get-Service ssh-agent).Status -ne 'Running') { Start-Service ssh-agent } } catch { Write-Warn 'Could not start ssh-agent service; continuing.' }
try { ssh-add $keyPath | Out-Null } catch { Write-Warn 'ssh-add may have failed (possibly already added).' }

# 5. ~/.ssh/config block
$configPath = Join-Path $sshDir 'config'
$cfgBlock = @'
Host github.com
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519
    AddKeysToAgent yes
    IdentitiesOnly yes
'@
if (Test-Path $configPath) {
    if (-not (Select-String -Path $configPath -Pattern 'Host github.com' -Quiet)) {
        Add-Content -Path $configPath -Value "`n$cfgBlock"
        Write-Step 'Appended github.com block to existing ssh config'
    } else { Write-Step 'ssh config already contains github.com host block' }
} else {
    Set-Content -Path $configPath -Value $cfgBlock
    Write-Step 'Created ssh config with github.com block'
}

# 6. Display public key for user to add (cannot automate web UI)
Write-Step 'Add the following public key to GitHub: Settings > SSH and GPG keys > New SSH key'
Write-Host '----- BEGIN PUBLIC KEY -----'
Get-Content "$keyPath.pub"
Write-Host '----- END PUBLIC KEY -----'

# Pause to allow user to add key (optional guidance)
Write-Warn 'If this is your first time adding the key, add it in GitHub NOW before testing push.'

# 7. Git repo prep
Write-Step 'Initializing / updating local git repository state'
if (-not (Test-Path (Join-Path (Get-Location) '.git'))) { git init | Out-Null }

# Stage & commit pending changes if any
$pending = git status --porcelain
if ($pending) {
    git add .
    git commit -m "Baseline commit for $RepoName" | Out-Null
    Write-Host 'Committed pending changes.'
} else { Write-Host 'No pending changes.' }

# Current branch
$currentBranch = (git symbolic-ref --short HEAD 2>$null)
if (-not $currentBranch) { $currentBranch = 'main'; git checkout -b main | Out-Null }
Write-Host "Current branch: $currentBranch"

# Ensure main branch exists (fast-forward or create pointing to HEAD)
if (-not (git branch --list main)) { git branch main | Out-Null }

# 8. Create repo via gh (if available & not skipped)
$repoFull = "$GitHubUser/$RepoName"
$repoUrlSSH = "git@github.com:$repoFull.git"
$ghExists = Get-Command gh -ErrorAction SilentlyContinue
if ($ghExists -and -not $SkipRepoCreate) {
    Write-Step "Attempting gh repo create $repoFull"
    try {
        gh repo view $repoFull 2>$null 1>$null
        Write-Host 'Repo already exists on GitHub.'
    } catch {
        gh repo create $repoFull --private --description "v5.0 probability map release" --push --source . --remote origin 2>$null | Out-Null
        Write-Host 'Created and pushed via gh CLI.'
    }
} else {
    Write-Step 'Configuring origin remote (manual creation may be required)'
    if ((git remote 2>$null) -contains 'origin') { git remote set-url origin $repoUrlSSH } else { git remote add origin $repoUrlSSH }
}

# 9. Push branches
Write-Step 'Pushing branches'
try { git push -u origin $currentBranch } catch { Write-Warn "Push of $currentBranch failed (maybe repo not yet created)." }
if ($currentBranch -ne 'main') {
    try { git push origin main } catch { Write-Warn 'Push of main failed.' }
}

# 10. Tag
if (-not $NoTag) {
    if (-not (git tag -l v5.0)) { git tag -a v5.0 -m 'Initial v5.0 probability map release' }
    try { git push origin v5.0 } catch { Write-Warn 'Tag push failed.' }
}

# 11. Test SSH auth (non-fatal)
Write-Step 'Testing SSH connection to GitHub'
try { ssh -T git@github.com } catch { Write-Warn 'SSH test produced an error (could still be fine if permission message).'}

Write-Step 'Summary'
Write-Host "Repository target: $repoUrlSSH"
Write-Host "Branches local: $(git branch --format='%(refname:short)' | Out-String)"
Write-Host 'Done. If pushes failed, ensure you added the SSH key and created the repo, then re-run with -SkipRepoCreate if repo exists.'
