# Tool Search Middleware

Progressive tool disclosure for LangChain agents: register a large tool catalog,
but only show the model a small **visible set** at any moment and let it pull in
the rest **on demand**.

## Why

When every bound tool is passed to the model at invocation (the default), two
things degrade as the catalog grows past ~20 tools:

- **Tool selection.** Function-calling accuracy drops as the number of tools
  rises — more hallucinated and incorrect invocations. (OpenAI's
  [function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
  documents this and recommends pairing with tool search.)
- **Context.** Tool schemas (≈200–800 tokens each) consume the context window
  before the user's query is even read. (Anthropic's
  [advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)
  introduced the Tool Search Tool for exactly this; Opus 4.5 improved 79.5% →
  88.1% with it enabled.)

The pattern that fixes both is **progressive disclosure**: hide most tool
schemas by default and reveal them as the agent needs them.

**Primary user story:** *I have 20+ tools and am seeing the model degrade on
tool choice and run up context. I want most of them hidden until needed.*

## Architecture: two middlewares, not one

There are two ways to perform the disclosure, and they are different enough —
mechanism, state, provider dependencies, determinism — that we ship them as
**two separate, explicit middlewares** rather than one middleware that secretly
dispatches between them:

| | `serverToolSearchMiddleware` | `clientToolSearchMiddleware` |
|---|---|---|
| Disclosure performed by | the **provider**, server-side | the **middleware**, in-process |
| Search mechanism | provider-native tool search | homegrown BM25 (overridable) |
| Provider support | Anthropic, OpenAI (gpt-5.4+) | any model |
| Client-side state | none (provider owns the working set) | `schemaState.disclosedTools` |
| `wrapToolCall` interception | no | yes (intercepts the search tool) |

**Why split instead of auto-dispatch.** A single auto-middleware would hide
provider-dependent behavior behind one import — the same code silently does very
different things depending on the model, which is hard to reason about, test, and
debug. Two named middlewares make the choice explicit and give each a config
surface tailored to what it actually supports.

**Consequence (documented honestly):** you pick the middleware that matches your
model. If you switch providers you may switch middleware. The client middleware
is the universal option that works everywhere.

## Shared concepts

- **`initialTools`** — the always-visible set, shown from turn 0. Everything else
  in the registered catalog is disclosed on demand. This is **opt-out**: by
  default a tool is disclosable; you list the exceptions you want hot up front.
- **Disclosed vs. undisclosed** — a tool is *disclosed* once it has entered the
  visible set; *undisclosed* tools are withheld from the model.
- **Visibility ≠ registration.** Disclosure only narrows what the model *sees*
  per call (`AgentNode` binds the visible set). Every tool stays registered and
  executable in `ToolNode`, which is why a freshly disclosed tool can be called
  immediately without re-registration.

---

## `clientToolSearchMiddleware`

Provider-agnostic. The middleware hides undisclosed tools, exposes a client-side
`tool_search` tool, and runs the search itself over the undisclosed catalog.

### Config

```ts
clientToolSearchMiddleware({
  initialTools?: StructuredToolInterface[]; // shown up front; rest disclosed on demand
  toolSearcher?: ToolSearcher;              // advanced: custom discovery/ranking (default BM25)
});
```

### Flow

```mermaid
sequenceDiagram
    participant A as Agent (model)
    participant M as clientToolSearchMiddleware
    participant C as Tool Catalog
    participant S as schemaState.disclosedTools

    Note over M: wrapModelCall (every call)
    M->>S: read disclosed tool names
    S-->>M: disclosed names
    M->>C: visible = initialTools + disclosed
    Note over M: undisclosed tools are withheld
    M->>A: bind [visible + tool_search], invoke

    Note over A: needs a capability it can't see
    A->>M: call tool_search(query)
    Note over M: wrapToolCall (intercepts tool_search)
    M->>C: search the undisclosed tools
    C-->>M: matching tool definitions
    M->>S: Command: add matched names
    M-->>A: ToolMessage: matched names<br/>+ descriptions + parameter schemas

    Note over M: wrapModelCall (next call)
    M->>S: read disclosed names
    S-->>M: disclosed names (now incl. matches)
    M->>A: bind [initialTools + disclosed + tool_search], invoke

    Note over A: agent calls a newly disclosed tool
    A->>M: call convert_currency(...)
    M-->>A: pass through → executed normally, result returned
```

- State records **tool names only**. There is **no eviction** in v1 (see Design
  decisions).
- A `tool_search` call with no/empty query returns a recoverable error
  `ToolMessage` (`status: "error"`) so the model can retry, rather than silently
  defaulting.

---

## `serverToolSearchMiddleware`

Delegates disclosure to the provider. The middleware injects the provider-native
search tool and forwards the catalog as deferrable; the provider holds the schemas
server-side and surfaces them via its own search. No client-side state, no
`wrapToolCall` interception.

### Config

```ts
serverToolSearchMiddleware({
  initialTools?: StructuredToolInterface[]; // shown up front; rest deferred to the provider
});
```

Injected native tool by provider:

- **Anthropic** — `{ type: "tool_search_tool_regex_20251119", name: "tool_search_tool_regex" }`
- **OpenAI** (gpt-5.4+, Responses API) — `{ type: "tool_search" }`

### Flow

```mermaid
sequenceDiagram
    participant AG as Agent Node
    participant M as serverToolSearchMiddleware
    participant P as Provider

    AG->>M: wrapModelCall(request)
    Note over M: inject provider-native search tool;<br/>forward initialTools eagerly + rest as deferrable
    M->>P: bind [initialTools + catalog(deferred) + native search], invoke
    Note over P: provider discloses tools server-side via its own search
    P-->>AG: model response

    Note over AG,P: discovery + disclosure happen inside the provider —<br/>no wrapToolCall interception, no client state
```

---

## API examples

```ts
import { createAgent } from "langchain";
import {
  clientToolSearchMiddleware,
  serverToolSearchMiddleware,
} from "langchain/agents/middleware";

// Anthropic / OpenAI — let the provider do it
const agent = createAgent({
  model: new ChatAnthropic({ model: "claude-sonnet-4-5" }),
  tools: [getWeather, sendEmail, /* ...20+ more */],
  middleware: [serverToolSearchMiddleware({ initialTools: [getWeather] })],
});

// Any model — provider-agnostic, in-process search
const agent = createAgent({
  model: someLocalModel,
  tools: [getWeather, sendEmail, /* ...20+ more */],
  middleware: [clientToolSearchMiddleware({ initialTools: [getWeather] })],
});
```

## Design decisions

- **Opt-out via `initialTools`, not a per-tool flag.** The core use case is "lots
  of tools, keep a few hot," so deferring by default and naming the exceptions is
  the natural shape. (We dropped the earlier `deferredToolGroup` opt-in marking.)
- **No eviction in v1.** Disclosed tools accumulate unbounded (with an internal
  runaway guard only). Eviction solves an unproven tail risk — re-bloat over very
  long sessions — and its failure mode (evicting a tool the model still needs →
  forced re-search, latency, confusion) is worse and less predictable than a bit
  of creep. We ship unbounded + instrumented and let eval data decide whether a
  policy (token-budget- or model-driven, *not* LRU-by-count) is ever justified.
- **`maxResults` is internal,** not a public knob — developers can't tune it
  meaningfully, and knobs need eval justification we don't yet have.
- **Two middlewares, not auto-dispatch** (see Architecture).

## Non-goals

- **Not a security or permission boundary.** Undisclosed tools remain registered
  and executable; the model can disclose any of them by searching. Do not use
  disclosure to gate dangerous tools.
- **Not for small catalogs.** Below ~20 tools the search overhead and the
  discoverability/awareness risks below outweigh the context savings.

## Failure modes to watch (eval axes)

- **Discoverability.** Disclosure makes tool description quality load-bearing for
  *availability*, not just selection — a tool search can't surface is effectively
  gone. Hard-to-describe must-haves belong in `initialTools`.
- **Awareness gap.** The model only discloses what it thinks to search for. If it
  doesn't realize a search would help, the capability is silently unavailable.
  Mitigated by a system-prompt nudge and `initialTools`. This is the sharpest
  correctness risk.
- **Latency/cost tradeoff.** Wins on prompt tokens, but adds a search round-trip
  per newly needed capability; net effect is task-shape dependent.
- **Long-session creep.** With no eviction, a long session can re-accumulate
  context. This is the trigger we watch to decide if eviction is ever needed.

## Open questions

- **`initialTools` for uncurated catalogs (MCP).** When tools come from servers
  you don't own, you can't hand-pick tool instances — should `initialTools` also
  accept name patterns/predicates?
- **Default system-prompt nudge** to address the awareness gap — own it in the
  middleware, or leave to the developer?
- **Determinism escape hatch** for tests/evals (force a specific path / disable
  disclosure)?
- **Naming.** Concept is "progressive tool disclosure"; current public names use
  "tool search" to mirror provider terminology — final call pending.
