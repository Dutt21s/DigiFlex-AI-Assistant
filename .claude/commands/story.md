---
description: Load a DFX Jira issue and propose a plan from its acceptance criteria
argument-hint: DFX-<number>
---

Plan the Jira story **$ARGUMENTS** (project DFX on iamsoumd.atlassian.net).

1. Read the issue with the Atlassian tools (`getJiraIssue`, view `evidence`): summary,
   description, acceptance criteria, priority, status, sprint, parent epic, issue links
   (what blocks it / what it blocks) and the latest comments. If an issue that blocks it
   is not Done, say so first.
2. Read the code the story touches (start from the architecture map in `CLAUDE.md`).
   Note anything in the ticket that is out of date with the code or conflicts with the
   rules in `CLAUDE.md` (e.g. deferred evals, force-push rules).
3. Reply with a short plan:
   - **Acceptance criteria** — listed as in the ticket, each with how it will be proven
     (test name / manual step).
   - **Approach** — the files to change and the design, in a few bullets.
   - **Risks** — start-up/data migrations (→ worktree + rehearsal on a copy), security
     (paths, outbound requests, untrusted content), new dependencies, UI changes that
     need a screenshot check.
   - **Questions** — only decisions that are genuinely the user's.
4. Do not change code or move the Jira issue until the user agrees with the plan; then
   follow the Jira workflow in `CLAUDE.md` (In Progress → … → Testing).
