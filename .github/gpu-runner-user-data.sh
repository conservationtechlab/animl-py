#!/bin/bash
# Startup script for the OpenStack GPU instance used by the test-gpu job in tests.yml.
# It registers the instance as a single-use GitHub Actions runner, runs one job,
# then powers the instance off. The workflow deletes the instance afterwards.
# __JITCONFIG__ is replaced by the workflow with a single-use runner config.
set -euo pipefail

# backstop: power off after 3 hours even if the runner never gets a job
shutdown -h +180

export DEBIAN_FRONTEND=noninteractive
# the job needs git, curl and the gh CLI (used to download model files)
apt-get -o DPkg::Lock::Timeout=300 update
apt-get -o DPkg::Lock::Timeout=300 install -y git curl gh

# the runner refuses to run as root, so use a dedicated user
id gh-runner &>/dev/null || useradd -m gh-runner
cd /home/gh-runner

VERSION=$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest \
  | grep -oP '"tag_name": "v\K[^"]+')
curl -fsSL "https://github.com/actions/runner/releases/download/v${VERSION}/actions-runner-linux-x64-${VERSION}.tar.gz" | tar xz
chown -R gh-runner:gh-runner /home/gh-runner

# takes one job, then exits and deregisters itself
sudo -u gh-runner ./run.sh --jitconfig "__JITCONFIG__" || true

shutdown -h now
