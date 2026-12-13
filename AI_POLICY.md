# AI Usage Policy

We welcome thoughtful use of AI coding tools (Copilot, ChatGPT, Claude, Cursor, etc.) as development aids. That said, every contributor is fully responsible for the code they submit, regardless of how it was produced. Additionally, we **require** contributors to **fully disclose** the tool used and how it was used.

Any violations of this policy, including misrepresenting AI tool usage, will lead to a **permanent ban** from contributing to the repository without any warnings.

**Guidelines:**

- **You must be able to explain and defend every line of your contribution.** If you cannot walk a reviewer through your changes, do not submit them.
- **PRs from new contributors are only reviewed live.** If you haven't had a PR merged in pgmpy before, join one of our PR review events on [Discord](https://discord.gg/DRkdKaumBs) to get your PR reviewed. We expect you to be able to explain your changes during the review.
- **Disclose all AI usage.** If you used AI for any part of your PR, including investigating the problem, fill in the AI usage disclosure in the PR template.
- **Test thoroughly.** AI-generated code often introduces subtle edge-case bugs. Do not rely on the AI tool to verify correctness. Think of your own edge cases for tests.
- **Follow project conventions.** Changes that ignore pgmpy's existing patterns are a common sign of unreviewed AI output. Go through your changes before asking for a review.
- **Write all text yourself.** You can use AI tools to understand issues, code, and feedback, but issues, PR descriptions, comments, and review replies must be written by you, without any use of AI, including for language improvements.

## Agent instructions

pgmpy includes instructions for AI coding agents: [`AGENTS.md`](AGENTS.md) for the whole repository, and task-specific skills in [`.agents/skills/`](.agents/skills/) in the [Agent Skills](https://agentskills.io) format. Nothing needs installing: agents that support these formats load them when run inside your clone, though some load project skills only after you mark the folder as trusted. If your agent reads instructions or skills only from its own files or directory, link those to `AGENTS.md` and `.agents/skills/`, and don't commit the links. Agent
instructions don't change the guidelines above: you are still responsible for every line you submit.
