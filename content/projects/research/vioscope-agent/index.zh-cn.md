---
title: "VioScope-agent"
summary: "服务于 VIOS 研究组的运营控制台与辅助决策 agent。"
status: "开发中"
role: "作者与维护者"
featured: true
weight: 10
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/vios-s/VioScope-agent"
---

{{< project-meta >}}

VioScope-agent 是爱丁堡大学 VIOS 研究组内部使用的运营控制台和辅助决策 agent，用 Mastra 和 TypeScript 构建，网页界面基于 Next.js。

## 它做什么

系统分三层：数据层（账号、项目状态和文件）、能力层，以及带登录、共享对话和通知的网页界面。

能力层包括主题组会支持、项目规划、投稿前评审，以及带引用出处的 wiki 问答。它给出的只是建议：任何写入和结论都由人来确认。

## 代码公开，数据私有

代码是通用的，采用 Apache-2.0 许可。组内的数据、技能和实验室材料不放在仓库里，而是放在单独的数据存储中。

## 当前状态

VioScope-agent 正在开发中。第一个稳定的内部版本是 v0.1，之后按路线图继续增加工作流功能。
