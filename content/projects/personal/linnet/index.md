---
title: "Linnet"
summary: "A personal AI morning briefing, published as a searchable digest site."
status: "running"
role: "Author and maintainer"
featured: true
weight: 30
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/Guesswhat-Studio/Linnet"
  - name: "Live site"
    url: "https://guesswhat-studio.github.io/Linnet/"
---

{{< project-meta >}}

Linnet collects arXiv papers, Hacker News stories, GitHub trends and the weather overnight, summarises them with an LLM, and publishes the result as your own searchable digest site.

## What it does

Each morning's briefing covers new arXiv papers that match your keywords, Hacker News stories above a score threshold you set, trending GitHub repositories in your area, and the weather. Optional sources can be switched on in the configuration. Daily, weekly and monthly archives stay on the published site.

You create your own repository from the template and use a setup wizard to pick sources and add your LLM key. After that it runs on GitHub Actions and GitHub Pages, so there is no server to maintain.

## Status

Linnet is running. The code is MIT-licensed, and the project has an English and a Chinese interface.
