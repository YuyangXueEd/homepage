---
title: "VioScope-agent"
summary: "An operations console and advisory agent for the VIOS research group."
status: "in development"
role: "Author and maintainer"
featured: true
weight: 10
showDate: false
links:
  - name: "GitHub"
    url: "https://github.com/vios-s/VioScope-agent"
---

{{< project-meta >}}

VioScope-agent is an internal operations console and advisory agent for the workflows of the VIOS research group at the University of Edinburgh. It is built with Mastra and TypeScript, with a Next.js web interface.

## What it does

The system has three layers: a data layer for accounts, project state and artifacts, a capability layer, and a web interface with sign-in, shared chat and notifications.

The capability layer covers theme-meeting support, project planning, pre-submission review, and wiki question answering with citations. Its answers are advisory: humans confirm any write and any verdict.

## Open code, private data

The code is generic and released under Apache-2.0. Group-specific data, skills and lab material stay outside the repository, in a separate datastore.

## Status

VioScope-agent is in development. The first stable internal build is v0.1, and the project is working through a roadmap of further workflow features.
