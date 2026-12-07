---
title: "kubmonitor_cli"
summary: "A terminal dashboard for Kubernetes, in the style of nvitop."
status: "v0.4.0"
role: "Author and maintainer"
featured: true
weight: 30
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/vios-s/kubmonitor_cli"
  - name: "PyPI"
    url: "https://pypi.org/project/kubmonitor-cli/"
---

{{< project-meta >}}

kubmonitor_cli is a terminal dashboard for Kubernetes clusters, inspired by `nvitop` and `btop`. It shows cluster quotas next to the metrics of the local machine in one text interface.

## What it does

Shared GPU clusters are hard to read from `kubectl` output alone. kubmonitor_cli shows live CPU, memory and GPU usage for a namespace, detects NVIDIA GPU models such as H100 and A100, and lets you open pod logs and `kubectl describe` output from the same screen. A per-user view lists live GPU allocation.

It also keeps a history of who ran what. `kubmonitor collect` snapshots running workloads into a SQLite database, `kubmonitor report` summarises that history per person and per project, and `kubmonitor validate` checks that job YAML carries the ownership labels (`owner`, `project`, `purpose`) before you deploy it.

## Install

```bash
pip install kubmonitor-cli
kubmonitor <namespace>
```

It runs on Linux, macOS and Windows, and uses your local `kubectl` configuration to reach the cluster. A `--mock` flag runs it on simulated data without a cluster.

## Status

The current release is v0.4.0.
