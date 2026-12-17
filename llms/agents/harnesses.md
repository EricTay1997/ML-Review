# Agent Harnesses

- Agent = **LLM + memory + tools + planning + action**.
- The harness is everything wrapped around the model that turns it into an agent: the loop, the tools, and the resource management.

## Three harness patterns

Source: [Harness Engineering for Self-Improvement (Lilian Weng, 2026-07)](https://lilianweng.github.io/posts/2026-07-04-harness/)

1. **Workflow automation**: a goal-oriented loop (plan → execute → observe/test → improve) repeated until the objective is met. Here the harness acts as an agent _runtime_.
   - ![weng_agent_loop.png](images/weng_agent_loop.png)[Source](https://lilianweng.github.io/posts/2026-07-04-harness/)
2. **File system as persistent memory**: durable artifacts (logs, diffs, summaries) live in files rather than in context, enabling long-horizon tasks that exceed the context window.
3. **Sub-agents and backend jobs**: spawn parallel sub-agents to explore hypotheses concurrently, with file-based status records and logs so the parallel work can be inspected.

The post also covers harness engineering for _self-improvement_ (workflow optimization, evolutionary search over harness designs, joint harness+weights optimization).

## Case study: a coding agent harness

- The loop instantiated for coding:
  - ![weng_coding_loop.png](images/weng_coding_loop.png)[Source](https://lilianweng.github.io/posts/2026-07-04-harness/)
- A representative tool inventory:

| Group | Tool definitions |
|---|---|
| File system | discovery: `glob`, `grep`, `ls` · read: `read`, `read_many` · modification: `write` (whole file), `edit` (exact-match string replace), `multi_edit`, `apply_patch` (structured diff) |
| Shell execution | `bash`, `PowerShell` |
| IO | `lsp`, git tools (`git_status`, `git_diff`, `git_commit`) |
| External context | MCP tools, Skills |
| Web search | `web_search`, `web_fetch`, browser tools |
| Artifacts | read docs/images; generate HTML, images |
| Backend processes | e.g. `CronCreate`, `CronDelete`, `CronList` |
| Agent delegation | e.g. `spawn_agent`, `resume_agent`, `wait_agent`, `list_agents`, `close_agent`, `interrupt_agent` |

## Context: dense but ephemeral memory

Source: [Dwarkesh — The next big breakthrough will be AIs learning on the job](https://www.dwarkesh.com/p/the-next-paradigm)

- The model allocates vastly more storage per _context_ token than per _training_ token. Using Llama 3 70B:
  - Per training token: $`\frac{70\text{B params} \times 16 \text{ bits}}{15\text{T training tokens}} \approx 0.075`$ bits
  - Per context token (BF16 KV cache): $`80 \text{ layers} \times 8 \text{ KV heads} \times 128 \text{ dims} \times 2\,(K,V) \times 2 \text{ bytes} = 327{,}680 \text{ bytes} = 320`$ KiB
  - Ratio: $`\frac{320\text{ KiB} \times 8}{0.075} \approx 35`$ million× more storage per token
- Caveats:
  - This measures _storage_, which isn't the same as learning. Weight compression is deliberate (distillation for generalization), while the KV cache doesn't compress at all.
  - Generated tokens add no new information. Their value is serial compute (see [Post-Training §Inference-time scaling](../post_training/notes.md#inference-time-scaling)).
- For harnesses: context is the highest-bandwidth channel into the model, but it is lost at session end with no consolidation. Dwarkesh's point is that this gap is the missing continual-learning paradigm.
  - Harness memory (pattern 2 above, compaction summaries below) is today's workaround: save what's in context to durable files.

## Compaction — how OpenCode does it

Source: [OpenCode](https://github.com/anomalyco/opencode) (`packages/opencode/src/session/compaction.ts`)

- Compaction is a **hidden agent** (all tool permissions denied) that produces a structured summary when the context overflows (or on manual compact).
- **Split head/tail**: recent turns (the "tail", ~clamp(25% of usable, 2k, 8k) tokens over the last 2 turns) are kept verbatim; older messages (the "head") get folded into the summary.
- **Anchored summaries**: the most recent prior summary is threaded back in as `<previous-summary>` and _updated_ (preserve still-true details, remove stale ones, merge new facts) instead of regenerated from scratch.
- The summary must fill a **fixed markdown skeleton**: `## Objective / ## Important Details / ## Work State (Completed / Active / Blocked) / ## Next Move / ## Relevant Files`.
  - Exact file paths, symbols, commands, and error strings are preserved.
  - It is capped at 4k tokens, and never mentions that compaction happened.
- Two distinct tool-output trimming mechanisms:
  - **Pruning** mutates the live context on a rolling basis. Walking backwards, tool _outputs_ beyond a 40k-token protection window are erased in place (call metadata kept), but only if ≥20k tokens can be reclaimed. The last 2 turns and `skill` outputs are protected.
  - **Truncation** only shrinks what the summarizer sees: each tool result is capped at 2,000 chars and media stripped for the summarize call, without altering stored history.
- The full history is never deleted from disk; only the slice sent to the model shrinks. After compacting, the session resumes by replaying the last user message (or a synthetic "continue" prompt).

## MCP

- **What it is**: an open protocol (Anthropic, Nov 2024) standardizing how agents/clients connect to servers that expose tools, resources, and prompts. With one JSON-RPC interface, connecting N clients to M integrations takes N+M implementations instead of N×M.
  - It standardizes the **boundary between the harness (MCP client) and the tool provider (MCP server)**:
    - the wire format (JSON-RPC over stdio or HTTP)
    - the method vocabulary (`initialize`, `tools/list`, `tools/call`, …)
    - tool self-description (`name`, `description`, `inputSchema` as JSON Schema; typed result blocks)
    - OAuth for remote servers
  - **The model never sees MCP.** The harness fetches schemas via `tools/list`, re-renders them into the provider's native function-calling format, routes the model's tool calls to servers via `tools/call`, and inserts results into context. At inference time the model sees schema + its own call + result, the same as for a built-in tool.
    - The native format differs per model. Qwen 3.5's native tool-calling format is XML (the Qwen3-Coder style: `<function=name><parameter=key>value</parameter></function>` inside `<tool_call>` tags) rather than JSON.
    - Parameter values are raw text, so code / multi-line arguments need no JSON string-escaping. Harnesses that assume Hermes-style JSON break until the parser targets the XML format.
  - This boundary makes sense because different parties sit on each side: GitHub writes one server, and every client connects with the same code path. Harnesses can still change their loading strategy and permissioning without protocol changes.
- **The shift to CLI (2025)**: loading many MCP servers front-loads tens of thousands of schema tokens into context, while models already know popular CLIs (`gh`, `aws`, `kubectl`) from pretraining. So many harnesses leaned back on shell + CLI tools.
  - The bloat comes from how clients used MCP: they called `tools/list` at startup and rendered every schema into every request. The call itself costs no context; only rendering schemas into the prompt does.
  - Hierarchical/lazy loading fixes it. Options:
    - a names-only index plus a search meta-tool that pulls full schemas on demand
    - a gateway server exposing `list_servers` / `list_tools` / `call_tool`
    - [code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp): servers become typed code stubs the agent greps/reads as needed, and intermediate results stay in variables instead of round-tripping through context
- **Auth, CLI vs MCP**:
  - CLI: individual CLIs do OAuth fine (`gh auth login` is scoped and revocable), but the credentials end up in the same shell the model runs commands in (`gh auth token`, `env`, config files). Each CLI also has its own interactive login, so a harness can't drive them uniformly, and shell-less or ephemeral surfaces have nowhere to keep per-machine credentials.
  - MCP: a remote server that needs auth returns a 401 pointing at the authorization server, so one client code path handles every server. The harness runs the browser OAuth flow once per server, then holds/refreshes the tokens and attaches them at the HTTP layer. The tokens never enter context, the model's tools give it no way to read them, and no per-machine state is needed.
- [The MCP blog](https://blog.modelcontextprotocol.io/) has more details.
