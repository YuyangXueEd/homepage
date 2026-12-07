---
title: "Skills-Charter"
summary: "Git-backed charters for reviewing and approving agent skills before runtime."
status: "0.1.0 preview"
role: "Author and maintainer"
featured: true
weight: 40
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/Guesswhat-Studio/Skills-Charter"
---

{{< project-meta >}}

Skills Charter uses a GitHub repository as the place where a team reviews and approves agent skills before they are installed.

## What it does

Teams copy public skills, generate local `SKILL.md` files, or keep instructions in chat history, and often cannot say who owns a skill, where it came from, or whether anyone reviewed it. In Skills Charter a skill enters as a candidate and gets a charter that records its source, owner, review evidence, policy checks, approval state, install target and runtime constraints. Only approved charters produce installable packages.

The project has a command-line tool for linting and for generating a `skills.json` registry, and a static web manager for browsing, editing and reviewing skill packages. It does not replace `npx skills` and it is not a marketplace.

## Status

This is the 0.1.0 preview, meant for workflow validation and early feedback. The manager is usable for browsing, importing, editing, linting and previewing the registry. Creating pull requests from the manager after GitHub sign-in, and full file-level editing, are not stable yet.
