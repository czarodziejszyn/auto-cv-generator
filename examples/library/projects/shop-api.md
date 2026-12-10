---
title: E-commerce Backend API
summary: REST API for a small online shop with payments, async order processing and an admin panel.
tech: [Python, Django, Django REST Framework, Celery, PostgreSQL, Redis, Stripe, pytest, GitHub Actions]
tags: [backend, web]
start: 2024-01
end: 2024-04
role: Freelance project for a local business
---
## Overview
Freelance project for a local ceramics shop moving from Instagram sales to its own online store.

## Implementation
Django REST Framework API for products, carts and orders, with Stripe payments and webhooks. Celery workers with Redis handle e-mail confirmations and stock synchronisation. The Django admin was customised so the owner can manage products without help.

## Quality
pytest suite with 90% coverage and a GitHub Actions pipeline running tests and deploying to a VPS. The shop processed over 1,200 orders in its first year.
