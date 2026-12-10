---
title: Huddle — Real-time Team Chat
summary: Slack-like chat app with channels, presence and message search, built with TypeScript end to end.
tech: [TypeScript, React, Node.js, Socket.IO, Redis, PostgreSQL, Prisma, Jest]
tags: [web, fullstack, realtime]
start: 2024-03
end: 2024-06
role: Team lead in a 4-person university team
---
## Overview
University software engineering course project, built by a team of four over one semester using two-week sprints.

## Backend
Node.js server with Socket.IO for real-time messaging and presence. Used Redis pub/sub so multiple server instances could share connections, load-tested to 2,000 concurrent sockets. PostgreSQL with Prisma ORM for persistence and full-text search over message history.

## Frontend and team
React frontend with optimistic updates and offline message queueing. As team lead I ran sprint planning, set up code review rules and the Jest test suite (82% coverage). The project received the highest grade in the course.
