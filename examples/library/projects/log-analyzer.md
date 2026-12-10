---
title: logsift — Fast Log Analysis CLI
summary: Command-line tool for filtering and aggregating large log files, written in Go.
tech: [Go, Cobra, GitHub Actions, goreleaser]
tags: [cli, open-source, performance]
start: 2024-07
end: 2024-08
links:
  - { label: GitHub, url: "https://github.com/alexnovak-demo/logsift" }
---
## Overview
Open-source CLI (120 GitHub stars) for querying JSON and plain-text logs with a small filter language, e.g. `level=error and latency>500ms | count by service`.

## Engineering
Streaming parser using goroutines to process files in parallel, about 6x faster than an equivalent grep/jq pipeline on a 5 GB benchmark. Releases for Linux, macOS and Windows are built automatically with GitHub Actions and goreleaser.
