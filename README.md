<!-- mcp-name: io.github.slowave-ai/slowave -->

---

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">中文</a>
</p>

<p align="center">
  <img src="img/slowave-logo-text.jpeg" alt="Slowave" width="450"/>
</p>
<p align="center">
  <b>Living memory layer across your coding agents and AI tools.</b>
</p>
<p align="center">
  <a href="https://pypi.org/project/slowave/"><img src="https://img.shields.io/pypi/v/slowave?color=2f6f4e" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-4c6f91" />
  <img src="https://img.shields.io/pypi/status/slowave?color=orange" />
  <img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg" />
</p>
<p align="center">
  Supports: Claude Code, Copilot CLI, Codex, Cursor, OpenCode, Windsurf/Devin Desktop, Cline, Antigravity, Pi, Claude Desktop
</p>

---

https://github.com/user-attachments/assets/02293631-56f3-49a7-85c6-adfb5fcab1a6

---
Slowave is a local MCP memory server that carries your decisions, constraints, and procedures across your coding sessions and AI tools.

Slowave adapts as you use it, building reusable context over time so your agent can learn from past experience.

It runs on your machine and requires no LLM API key for memory maintenance. The local dashboard lets you inspect what your agent remembers and which memories it finds valuable.

At the core Slowave is built around a simple concept:

> **Reasoning and memory feed each other in a continuous loop.**

```mermaid
graph LR
    LLM["Reasoning<br/>(Claude, Codex, Copilot, etc.)"]
    MEM["Memory<br/>(Slowave)"]
    
    LLM -->|Feedback| MEM
    MEM -->|Retrieve| LLM
    MEM -->|Adapt| MEM
```

Slowave retains what helps agents achieve their goals, weakens what does not, and continuously adapts based on use. It does this through a continuous feedback loop between your agent and its memory. It works on 5 simple MCP endpoints:

> **activate → remember → recall → feedback → commit**


Memory is continuously reshaped by use rather than a static collection of facts waiting to be retrieved.

- **Keep context across tasks:** Your agents can reuse recorded decisions, preferences, constraints, and lessons.
- **Evolves through feedback:** Useful memories grow stronger, irrelevant ones lose priority, stale knowledge can be superseded.
- **Learns from experience:** Decisions, outcomes, and multi-step solutions can become reusable context your agents can act on.
- **Runs locally:** Slowave stores memory in SQLite and does not send it to a hosted memory service.
- **No LLM API key:** The memory core performs maintenance and retrieval without LLM calls or an LLM API key.
- **Inspectable and measurable:** Review memories, retrievals, feedback, procedures, and system performance in the local dashboard.

The first useful payoff is simply not having to repeat the same constraint in the next task. 

Over time, the way you work becomes reusable context for your agent.


<p align="center">
  <a href="img/cross-client.jpg"><img src="img/cross-client.jpg" alt="Cross-client reuse matrix: rows are the client that formed the knowledge, columns the client that used it. The largest flow is 292 uses from Claude Code to Codex." width="70%"></a>
  <br><strong>What Claude Code learns, Codex can use.</strong><br><em>457 agent-reported reuses across clients in one developer's real history. Rows: where the knowledge was formed. Columns: where it was used.</em>
</p>

<p align="center">
  <sub><a href="#supported-clients">Platform coverage and setup details</a></sub>
</p>

## Installation

To install and configure all clients in one go:

```bash
pipx install slowave
slowave setup
```

To configure just one client at a time, see the [installation reference](docs/install.md).

> [!IMPORTANT]
> **No LLM API key required.**

### Upgrading Slowave

When upgrading to a new version:

```bash
slowave stop
pipx upgrade slowave
slowave setup
```

If you are in the middle of a coding client session while upgrading you might have to close the session and re-open it (via `/resume` command or similar, depending on client). 

> [!IMPORTANT]
> **Upgrading with existing memories?** `slowave setup` rebuilds the vectors that
> search reads. To rebuild every vector (consolidation, cue matching and graph
> views) and reclaim unused space, run the migration in
> [Rebuilding embeddings](docs/install.md#rebuilding-embeddings).


## Workflow

You keep working with your agent as usual. 

You can switch agents or start new sessions. 

Slowave enriches your agents context with relevant memories and procedures. Your agent feedbacks Slowave on what was useful. Slowave keeps building relevant context for your agents in the background.



```mermaid
sequenceDiagram
    actor User as You
    participant Agent as Your Agent<br/>(Claude Code, Codex, etc.)
    participant Slowave
    participant Worker as Slowave Worker

    User->>Agent: Prompt
    Agent->>Slowave: Activate: Start task (set goal)
    Slowave-->>Agent: Relevant memories and procedures

    opt 
        Agent->>Slowave: Remember: Save new knowledge
    end

    opt 
        Agent->>Slowave: Recall: Look up more context
        Slowave-->>Agent: Matching memories and procedures
    end

    Agent->>Agent: Reason upon enriched context, work on the task
    Agent->>Slowave: Feedback: Assess retrieved context
    Agent->>Slowave: Commit: Record outcome
    Slowave-->>Agent: Task outcome saved, session closed
    Agent-->>User: Deliver the result

    Worker->>Slowave: Consolidate, reinforce, decay memories
```


## Dashboard

The local dashboard shows what Slowave is actually doing with your agent's memory over time: what it remembers, what it retrieves, and what your agent reports using.

As your history grows, you can follow a memory from where it came from to the tasks where it was later retrieved and used. You can inspect learned procedures, see when retrieved context was useful or irrelevant, and understand whether Slowave is helping your agent reuse past work rather than simply accumulating memories.

Start the dashboard with:

```bash
slowave dashboard
```

From the dashboard you can:

- **Inspect memories:** see what was saved, where it came from, its current state, and when it was later retrieved or used.
- **Inspect procedures:** review reusable methods captured from previous work and see when they are retrieved and reused.
- **Trace retrievals:** see the request, the context Slowave actually returned, and the feedback reported by the agent.
- **Follow sessions:** open the session behind any memory, procedure, or retrieval and step through its ordered Slowave calls, feedback, and linked memories.
- **Explore memory connections:** browse relationships and associations between memories.
- **Check system health:** inspect the database, background maintenance, and local services.

The overview also helps answer whether the memory loop is working: how many memories and procedures exist, what share of the assessed ones has been used at least once, whether feedback is being recorded, and how creation, retrieval, and use change over time. The Retrieval and Procedures pages break down how often results were used, not used, or irrelevant. Use is reported by the agent.

Slowave also shows a rough estimate of the context returned through all MCP endpoints, so you can keep an eye on memory overhead.

<p align="center">
    <a href="img/overview.jpg"><img src="img/overview.jpg" alt="Slowave dashboard overview: memory and procedure totals, usage rates, estimated token use, task adoption and cross-client reuse" width="90%"></a>
    <br><em>The overview shows whether memory is being reused. In the cross-client matrix, rows are the client that formed the knowledge and columns the client that used it. Captured on 2 January 2027, so the January point covers two days.</em>
</p>

<table>
  <tr>
    <td width="50%" valign="top"><a href="img/retrieval.jpg"><img src="img/retrieval.jpg" alt="Retrieval detail: a request, the two memories and one procedure returned, and whether each was used, not used or irrelevant"></a><br><strong>Retrieval: </strong>what was returned, and what was actually used</td>
    <td width="50%" valign="top"><a href="img/sessions.jpg"><img src="img/sessions.jpg" alt="Session detail: outcome, verification, and the activate, feedback and commit calls in order"></a><br><strong>Session: </strong>the full call log, from activation to commit</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="img/memories.jpg"><img src="img/memories.jpg" alt="Memory detail: a saved preference, how often it was used, and the sessions that created or retrieved it"></a><br><strong>Memory: </strong>what was saved, where it came from, and the tasks that retrieved it</td>
    <td width="50%" valign="top"><a href="img/procedures.jpg"><img src="img/procedures.jpg" alt="Procedure detail: ordered steps, when it applies, and counts of helped, no effect and harmed"></a><br><strong>Procedure: </strong>steps, when they apply, and whether reuse helped</td>
  </tr>
</table>


## Supported clients

Client coverage is actively expanding. Suggest more integrations or report broken ones with setup details.

✅ = supported. Copilot validation limits are listed below.

| Client         | macOS | Linux | Windows | Setup                                    |
|----------------|--|--|--|------------------------------------------|
| <img src="img/clients/claude.svg" alt="" title="Claude Code" width="20" height="20" align="center" />&nbsp; [Claude Code](integrations/claude-code/README.md) | ✅ | ✅ | ✅ | `slowave setup --client claude-code` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="img/clients/copilot-dark.svg" /><img src="img/clients/copilot.svg" alt="" title="Copilot CLI" width="20" height="20" align="center" /></picture>&nbsp; [Copilot CLI](integrations/copilot/README.md) | ✅ | ✅ | ✅ | `slowave setup --client copilot` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="img/clients/openai-dark.svg" /><img src="img/clients/openai.svg" alt="" title="Codex" width="20" height="20" align="center" /></picture>&nbsp; [Codex](integrations/codex/README.md) | ✅ | ✅ | ✅ | `slowave setup --client codex` |
| <img src="img/clients/cursor.svg" alt="" title="Cursor" width="20" height="20" align="center" />&nbsp; [Cursor](integrations/cursor/README.md) | ✅ | ✅ | ✅ | `slowave setup --client cursor` ¹ |
| <img src="img/clients/opencode-mark.svg" alt="" title="OpenCode" width="20" height="20" align="center" />&nbsp; [OpenCode](integrations/opencode/README.md) | ✅ | ✅ | ✅ | `slowave setup --client opencode` |
| <img src="img/clients/windsurf.svg" alt="" title="Windsurf" width="20" height="20" align="center" />&nbsp; [Windsurf](integrations/windsurf/README.md) | ✅ | ✅ | ✅ | `slowave setup --client windsurf` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="img/clients/cline-dark.svg" /><img src="img/clients/cline.svg" alt="" title="Cline" width="20" height="20" align="center" /></picture>&nbsp; [Cline](integrations/cline/README.md) | ✅ | ✅ | ✅ | `slowave setup --client cline` |
| <img src="img/clients/antigravity.svg" alt="" title="Antigravity" width="20" height="20" align="center" />&nbsp; [Antigravity](integrations/antigravity/README.md) | ✅ | ✅ | ✅ | `slowave setup --client antigravity` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="img/clients/pi-dark.svg" /><img src="img/clients/pi.svg" alt="" title="Pi" width="20" height="20" align="center" /></picture>&nbsp; [Pi](integrations/pi/README.md) | ✅ | ✅ | ✅ | `slowave setup --client pi` |
| <img src="img/clients/claude.svg" alt="" title="Claude Desktop" width="20" height="20" align="center" />&nbsp; [Claude Desktop](integrations/claude-desktop/README.md) | ✅ | ✅ | ✅ | `slowave setup --client claude-desktop` ¹ |
| All the above |  |  |  | `slowave setup` |

¹ requires one manual paste after setup

Copilot support targets local CLI execution. Automated integration tests pass, and
native configuration discovery is verified on macOS. A user also confirmed memory
reads and writes through Copilot CLI on macOS. Full model-driven lifecycle and native
Windows/Linux qualification remain pending. IDE, desktop, and hosted/cloud
Copilot support is deferred.

> [!IMPORTANT]
> The default embedding model downloads from Hugging Face on first use (~45 MB, cached locally). Subsequent runs work offline.
>
> Memory is stored in plaintext in the current OS user's application-data directory. Slowave does not send it to a hosted memory service. See [runtime data location](docs/install.md#runtime-data-location).


## How Slowave memory works

Slowave works through 5 simple MCP tools:

- `Activate`: start a task and load relevant memory.
- `Remember`: save a fact, decision, preference, or instruction.
- `Recall`: search memory during a task.
- `Feedback`: assess retrieved memories as `used`, `not_used`, `unassessable`, `irrelevant`, `already_known`, or `stale`.
- `Commit`: save the task outcome and any reusable procedure.

A **background worker** consolidates relevant memories and procedures.

### Slowave MCP lifecycle

```mermaid
flowchart LR
    A[Agent task] --> B[1. <i>activate</i><br/>start session]
    B --> C[Scoped retrieval<br/>and session]
    C --> D[Agent reasoning]
    D --> E[2. <i>remember</i><br/>durable claims]
    D --> F[3. <i>recall</i><br/>mid-task lookup]
    C --> G[4. <i>feedback</i><br/>target assessments]
    F --> G
    E --> H[5. <i>commit</i><br/>outcome and verification]
    G --> H
    H --> I[(Local SQLite<br/>raw events and evidence)]
    I --> J[Offline consolidation]
    J --> K[(Episodes, prototypes,<br/>schemas, relations)]
    K --> C
```

See [architecture.md](docs/architecture.md) and [design.md](docs/design.md) for details.


## Boundaries

- Slowave is a memory layer, not a reasoning engine.
- It cannot recall information that was never recorded.
- Memory quality depends on the client agent and the feedback it provides.
- Slowave adds token overhead from tool calls and retrieved context.
- The local SQLite database is plaintext by default; protect it with OS permissions or full-disk encryption.

> [!IMPORTANT]
> Slowave is public beta software. APIs, configuration, and storage schema may change, and migrations are not guaranteed before stable release.

## Evaluation

The current evaluation notes report preliminary retrieval-evidence results,
methodology and limitations. They do not claim end-to-end agent accuracy or a
comparison against other memory systems. See [benchmarks.md](docs/benchmarks.md)
before treating any result as a production-quality claim.


## Documentation

- [Mintlify documentation](https://slowave-ai.mintlify.app/): full auto-generated documentation
- [design.md](docs/design.md): design rationale, boundaries, and positioning
- [architecture.md](docs/architecture.md): brain-inspired memory model and lifecycle
- [install.md](docs/install.md): installation, setup, lifecycle instructions, modified files, and removal
- [benchmarks.md](docs/benchmarks.md): benchmark results and methodology
- [troubleshooting.md](docs/troubleshooting.md): daemon, worker, dashboard, client integration, database, backup/restore


## Contributing

Slowave is open source under the AGPL-3.0-or-later license.

Contributions are welcome, especially in:

- installation and setup quality
- client integrations
- performance optimization

See [CONTRIBUTING.md](./CONTRIBUTING.md) before submitting a pull request.


## License

Slowave is open source under the [GNU AGPL-3.0-or-later](LICENSE) license.
