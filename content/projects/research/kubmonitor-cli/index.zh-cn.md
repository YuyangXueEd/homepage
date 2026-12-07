---
title: "kubmonitor_cli"
summary: "仿 nvitop 风格的 Kubernetes 终端监控面板。"
status: "v0.4.0"
role: "作者与维护者"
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

kubmonitor_cli 是一个 Kubernetes 集群的终端监控面板，灵感来自 `nvitop` 和 `btop`。它在同一个文本界面里同时显示集群配额和本机指标。

## 它做什么

只看 `kubectl` 的输出，很难读懂一个共享 GPU 集群的状态。kubmonitor_cli 实时显示某个命名空间的 CPU、内存和 GPU 使用情况，能识别 H100、A100 等 NVIDIA GPU 型号，并可在同一界面查看 Pod 日志和 `kubectl describe` 输出。按用户视图会列出实时的 GPU 分配情况。

它还能记录“谁跑了什么”。`kubmonitor collect` 把正在运行的工作负载快照写入 SQLite 数据库，`kubmonitor report` 按人和按项目汇总历史记录，`kubmonitor validate` 在部署前检查作业 YAML 是否带有所需的归属标签（`owner`、`project`、`purpose`）。

## 安装

```bash
pip install kubmonitor-cli
kubmonitor <namespace>
```

支持 Linux、macOS 和 Windows，通过本机的 `kubectl` 配置连接集群。`--mock` 参数可以在没有集群时用模拟数据运行。

## 当前状态

当前版本是 v0.4.0。
