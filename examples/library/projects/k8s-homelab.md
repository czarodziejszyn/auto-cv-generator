---
title: GitOps Homelab Cluster
summary: Self-hosted Kubernetes cluster managed fully through GitOps, with monitoring and automated TLS.
tech: [Kubernetes, k3s, Terraform, Helm, Argo CD, Prometheus, Grafana, Ansible, Linux]
tags: [devops, infrastructure, cloud]
start: 2023-09
end: present
---
## Setup
Three-node k3s cluster on mini PCs, provisioned with Ansible. Cloud resources (DNS, object storage backups) are managed with Terraform.

## GitOps
Every workload is declared in a Git repository and deployed by Argo CD using Helm charts, so the whole cluster can be rebuilt from scratch in under 30 minutes. Renovate bot keeps chart versions up to date.

## Observability
Prometheus and Grafana dashboards with alerting to Discord. cert-manager issues TLS certificates automatically. Hosts ~15 services including a password manager, media server and CI runners for personal projects.
