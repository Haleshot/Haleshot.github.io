---
layout: ../layouts/AboutLayout.astro
title: "AI"
description: "My approach to using AI tools in writing and development work"
---

*Last updated: December 2026*

**The rule: if I can't explain it in my own words, I don't write about it.** My name is on the post, so I'm the one who has to answer when a reader asks "wait, is this right?"

A lot of what I write is docs, and I help run [Write the Docs India](https://write-the-docs-india.github.io/). Alex Garnett's talk at Write the Docs Portland 2025, [Docs AI Tooling is Better (and Better for Us) than You Think](https://www.writethedocs.org/conf/portland/2025/speakers/#speaker-alex-garnett-docs-ai-tooling-is-better-and-better-for-us-than-you-think-alex-garnett), starts from "We do not want AI to write the docs" and ends up impressed by AI that *reads* them instead (docs search that cites its sources, for one).

## What I use

I do draft with a model, though. Claude (Opus 5.5) in [Claude Code](https://www.anthropic.com/claude-code) does most of the drafting, and GPT Sol 6 in [Codex](https://openai.com/codex/) helps with research and outlines. For research I run both. Before any drafting starts, they get a set of rules and a workflow I've put together (not public).

## What I don't use it for

Verifying things. That would be the model checking its own work.

## Before I publish

I check everything. I leave a lot of nit comments on other people's work, so I read my own drafts the same way, as if someone else wrote them. Any source a model points me to, I open and read before anything from it goes in.

## Disclosing it

On PRs, yes. Most of my work has been on notebook tools and platforms, so I follow what the Jupyter and scientific Python projects do. JupyterLab's [PR template](https://github.com/jupyterlab/jupyterlab/blob/main/.github/pull_request_template.md) has a good way of doing it: an "AI usage" section where you say what AI generated and which tools and models you used. My PRs carry a note along those lines, like CocoIndex [#1621](https://github.com/cocoindex-io/cocoindex/pull/1621) and [#1425](https://github.com/cocoindex-io/cocoindex/pull/1425).

---

I wrote the longer version of this in [Somebody has to read it](/posts/somebody-has-to-read-it/).

> This page is inspired by [Damola Morenikeji's AI Manifesto](https://www.bydamo.la/p/ai-manifesto) and [Jake Worth's AI page](https://www.jakeworth.com/ai/).
