---
title: "Linnet"
summary: "个人 AI 晨报，发布为可搜索的摘要网站。"
status: "运行中"
role: "作者与维护者"
featured: true
weight: 30
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/Guesswhat-Studio/Linnet"
  - name: "在线站点"
    url: "https://guesswhat-studio.github.io/Linnet/"
---

{{< project-meta >}}

Linnet 在夜间收集 arXiv 论文、Hacker News 故事、GitHub 趋势和天气，用大语言模型生成摘要，再发布成一个属于你自己的、可搜索的摘要网站。

## 它做什么

每天早上的简报包括：匹配你关键词的 arXiv 新论文、超过你设定分数线的 Hacker News 故事、你所关注领域的 GitHub 热门仓库，以及天气。可选的信息源可以在配置里打开。日报、周报和月报的归档都保留在发布的网站上。

你从模板创建自己的仓库，用设置向导选择信息源并填入自己的 LLM 密钥。之后它靠 GitHub Actions 和 GitHub Pages 运行，不需要维护服务器。

## 当前状态

Linnet 正在运行。代码采用 MIT 许可，提供英文和中文界面。
