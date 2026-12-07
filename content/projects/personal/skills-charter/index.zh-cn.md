---
title: "Skills-Charter"
summary: "基于 Git 的章程，在运行前审查并批准 agent 技能。"
status: "0.1.0 预览版"
role: "作者与维护者"
featured: true
weight: 40
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/Guesswhat-Studio/Skills-Charter"
---

{{< project-meta >}}

Skills Charter 把一个 GitHub 仓库当作团队审查和批准 agent 技能的地方，技能经过批准后才会被安装。

## 它做什么

团队常常直接拷贝公开技能、自己生成 `SKILL.md`，或者把指令散落在聊天记录里，结果说不清一个技能归谁、来自哪里、有没有人审过。在 Skills Charter 里，技能先作为候选进入，并得到一份章程，记录它的来源、负责人、审查证据、策略检查、批准状态、安装目标和运行约束。只有获批的章程才会生成可安装的包。

项目包含一个用于检查和生成 `skills.json` 注册表的命令行工具，以及一个用于浏览、编辑和审查技能包的静态网页管理器。它不取代 `npx skills`，也不是应用市场。

## 当前状态

这是 0.1.0 预览版，用于验证工作流并收集早期反馈。管理器可以用来浏览、导入、编辑、检查和预览注册表；登录 GitHub 后从管理器创建 PR，以及完整的文件级编辑，目前还不稳定。
