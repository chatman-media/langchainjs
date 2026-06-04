import {
  tool,
  type ClientTool,
  type ServerTool,
  type StructuredToolInterface,
  isStructuredTool,
} from "@langchain/core/tools";
import type { InferInteropZodInput } from "@langchain/core/utils/types";
import { z } from "zod/v4";
import { createMiddleware } from "../middleware.js";
import type { LanguageModelLike } from "@langchain/core/language_models/base";
import type {
  ChatModelProvider,
  ConfigurableModel,
} from "../../chat_models/universal.js";
import { toJsonSchema } from "@langchain/core/utils/json_schema";
import { Command } from "@langchain/langgraph";
import { ToolMessage } from "@langchain/core/messages";

/**
 * Where tool search executes. Server-side tool search is only supported by a
 * limited number of model providers.
 */
const EXECUTION_ENVIRONMENTS = ["auto", "server", "client"] as const;
export type ExecutionEnvironment = (typeof EXECUTION_ENVIRONMENTS)[number];
const DEFAULT_EXECUTION_ENVIRONMENT: ExecutionEnvironment = "auto";

const DEFAULT_MAX_RESULTS = 5;
const DEFAULT_MAX_LOADED_TOOLS = 10;
const SEARCH_TOOL_NAME = "search_tools";

/**
 * Okapi BM25 parameters (standard defaults): k1 controls term-frequency
 * saturation, b controls document-length normalization.
 */
const BM25_K1 = 1.2;
const BM25_B = 0.75;

/**
 * Searches the deferred tools (`candidates`) and returns the discovered tools to
 * surface to the model.
 */
export type ToolSearcher = (
  query: string,
  candidates: StructuredToolInterface[],
  maxResults: number
) => StructuredToolInterface[] | Promise<StructuredToolInterface[]>;

const contextSchema = z.object({
  /**
   * Where tool search executes. Server-side tool search is only supported by a
   * limited number of model providers.
   *
   * - `"auto"`: use server-side tool search when the provider supports it, and
   *   fall back to client-side search otherwise.
   * - `"server"`: always use the provider's server-side tool search.
   * - `"client"`: always use client-side tool search, which works with any
   *   tool-calling model.
   *
   * @default "auto"
   */
  executionEnvironment: z.enum(EXECUTION_ENVIRONMENTS).optional(),
  /**
   * Maximum number of tools surfaced per search.
   * @default 5
   */
  maxResults: z.number().int().min(1).optional(),
});

const stateSchema = z.object({
  loadedTools: z
    .array(z.object({ toolName: z.string(), lastUsedTurn: z.number() }))
    .default([]),
});

export type ToolSearchMiddlewareConfig = InferInteropZodInput<
  typeof contextSchema
> & { toolSearcher?: ToolSearcher; maxLoadedTools?: number };

type ServerSearchCapableProvider = Extract<
  ChatModelProvider,
  "anthropic" | "openai"
>;
type DetectedProvider = ServerSearchCapableProvider | "other";
type ExecutionPlan =
  | { execution: "server"; provider: ServerSearchCapableProvider }
  | { execution: "client" };

/**
 * Lowercase and split into terms, also splitting identifiers so tool names match
 * natural-language queries (`get_weather` / `getWeather` → `get`, `weather`).
 */
function tokenize(text: string): string[] {
  return text
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

/**
 * The searchable text for a tool: its name, description, and parameter
 * names/descriptions (mirroring the fields native tool search matches against).
 */
function toolSearchText(t: StructuredToolInterface): string {
  const parts = [t.name, t.description];
  try {
    const schema = toJsonSchema(t.schema) as {
      properties?: Record<string, { description?: string }>;
    };
    for (const [name, prop] of Object.entries(schema.properties ?? {})) {
      parts.push(name, prop?.description ?? "");
    }
  } catch {
    /* schema not convertible — name + description is enough */
  }
  return parts.join(" ");
}

/**
 * Default tool searcher: Okapi BM25 over the candidate tools, scoring each tool's
 * searchable text against the query. Corpus statistics (document frequency,
 * average length) are computed over `candidates` on each call.
 */
const bm25Search: ToolSearcher = (query, candidates, maxResults) => {
  const docs = candidates.map((t) => tokenize(toolSearchText(t)));
  const n = docs.length;
  if (n === 0) return [];
  const avgdl = docs.reduce((sum, doc) => sum + doc.length, 0) / n;

  const docFrequency = new Map<string, number>();
  for (const doc of docs) {
    for (const term of new Set(doc)) {
      docFrequency.set(term, (docFrequency.get(term) ?? 0) + 1);
    }
  }
  const idf = (term: string): number => {
    const df = docFrequency.get(term) ?? 0;
    return Math.log((n - df + 0.5) / (df + 0.5) + 1);
  };

  const queryTerms = tokenize(query);
  return candidates
    .map((toolDef, i) => {
      const doc = docs[i];
      const termFrequency = new Map<string, number>();
      for (const term of doc) {
        termFrequency.set(term, (termFrequency.get(term) ?? 0) + 1);
      }
      let score = 0;
      for (const term of queryTerms) {
        const tf = termFrequency.get(term) ?? 0;
        if (tf === 0) continue;
        score +=
          (idf(term) * (tf * (BM25_K1 + 1))) /
          (tf + BM25_K1 * (1 - BM25_B + (BM25_B * doc.length) / avgdl));
      }
      return { toolDef, score };
    })
    .filter((scored) => scored.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, maxResults)
    .map((scored) => scored.toolDef);
};

const searchTool = tool(
  async () => {
    throw new Error(
      `${SEARCH_TOOL_NAME} execution must be handled via wrapToolCall`
    );
  },
  {
    name: SEARCH_TOOL_NAME,
    description:
      "Search for additional tools relevant to the user's goal. Returns matching tool names, " +
      "descriptions, and parameter schemas. Only call this when none of your already-available " +
      "tools fit — discovered tools stay available across turns.",
    schema: z.object({
      query: z.string().describe("Keywords describing the capability you need"),
    }),
  }
);

/**
 * TODO: maybe widen the input type. No real need to constrain it to StructuredToolInterface
 * so long as it improves ergonomics
 */
export function deferredToolGroup<T extends StructuredToolInterface>(
  tools: T[]
) {
  return tools.map((t) => {
    (t as { extras?: Record<string, unknown> }).extras = {
      ...(t as { extras?: Record<string, unknown> }).extras,
      defer_loading: true,
    };
    return t;
  });
}

/**
 * TODO: These docs will likely change significantly following review
 */
export function toolSearchMiddleware(config: ToolSearchMiddlewareConfig = {}) {
  const { toolSearcher, ...creationDefaults } = config;
  let deferredCatalog: StructuredToolInterface[] = [];

  return createMiddleware({
    name: "ToolSearch",
    contextSchema,
    stateSchema,

    wrapModelCall: (request, handler) => {
      const tools = request.tools ?? [];
      const deferred = tools.filter(isDeferred);

      // Eagerly check to ensure a valid `executionEnvironment`. Fail-fast should apply
      // with incorrect config even if it's just a pass-thru
      const executionEnvironment =
        request.runtime.context.executionEnvironment ??
        creationDefaults.executionEnvironment ??
        DEFAULT_EXECUTION_ENVIRONMENT;

      const provider = getModelProvider(request.model);
      const executionPlan = resolveExecution(executionEnvironment, provider);

      // No deferred tools means nothing to search. Pass thru
      if (deferred.length === 0) return handler(request);

      // If tool search is to be executed server-side, pass tools + tool search tool
      // to the handler
      if (executionPlan.execution === "server") {
        const nativeSearchTool = createServerToolSearchTool(
          executionPlan.provider
        );
        return handler({ ...request, tools: [...tools, nativeSearchTool] });
      }

      // Otherwise, execute client-side search.
      deferredCatalog = deferred;
      const loadedNames = new Set(
        request.state.loadedTools.map((t) => t.toolName)
      );
      const visible = tools.filter(
        (t) => !isDeferred(t) || loadedNames.has(t.name)
      );

      return handler({ ...request, tools: [...visible, searchTool] });
    },

    wrapToolCall: async (request, handler) => {
      if (request.toolCall.name !== SEARCH_TOOL_NAME) return handler(request);

      const { query } = request.toolCall.args as { query?: string };

      // If the model failed to populate a query, short-circuit
      if (!query) {
        return new ToolMessage({
          status: "error",
          content: `${SEARCH_TOOL_NAME} requires a non-empty "query".`,
          tool_call_id: request.toolCall.id!,
          name: SEARCH_TOOL_NAME,
        });
      }

      const context = contextSchema.parse(request.runtime.context ?? {});

      const maxResults =
        context.maxResults ??
        creationDefaults.maxResults ??
        DEFAULT_MAX_RESULTS;
      const maxLoadedTools =
        creationDefaults.maxLoadedTools ?? DEFAULT_MAX_LOADED_TOOLS;

      const searchFn = toolSearcher ?? bm25Search;

      // Search for tools
      const loadedNames = new Set(
        request.state.loadedTools.map((t) => t.toolName)
      );
      const candidates = deferredCatalog.filter(
        (t) => !loadedNames.has(t.name)
      );
      const discoveredTools = await searchFn(query, candidates, maxResults);

      // Merge newly-discovered tools into the loaded set, then
      // write-time prune to maxLoadedTools (drop the least-recently-used).
      const turn = request.state.messages.length;
      const recencyByName = new Map(
        request.state.loadedTools.map((d) => [d.toolName, d.lastUsedTurn])
      );
      for (const dt of discoveredTools) recencyByName.set(dt.name, turn);
      const loadedTools = [...recencyByName]
        .map(([toolName, lastUsedTurn]) => ({ toolName, lastUsedTurn }))
        .sort((a, b) => b.lastUsedTurn - a.lastUsedTurn)
        .slice(0, maxLoadedTools);

      return new Command({
        update: {
          loadedTools,
          messages: [
            new ToolMessage({
              content: JSON.stringify({
                tools: discoveredTools.map(describeTool),
              }),
              tool_call_id: request.toolCall.id!,
              name: SEARCH_TOOL_NAME,
            }),
          ],
        },
      });
    },
  });
}

function isDeferred(
  tool: ServerTool | ClientTool
): tool is StructuredToolInterface {
  return (
    isStructuredTool(tool) &&
    (tool as { extras?: { defer_loading?: unknown } }).extras?.defer_loading ===
      true
  );
}

function getModelProvider(model: LanguageModelLike): DetectedProvider {
  const name = model.getName();
  const configured =
    name === "ConfigurableModel"
      ? (model as ConfigurableModel)._defaultConfig?.modelProvider
      : undefined;
  if (name === "ChatAnthropic" || configured === "anthropic")
    return "anthropic";
  if (name === "ChatOpenAI" || configured === "openai") return "openai";
  return "other";
}

function supportsServerToolSearch(
  provider: DetectedProvider
): provider is ServerSearchCapableProvider {
  return ["anthropic", "openai"].includes(provider);
}

function createServerToolSearchTool(
  provider: Extract<DetectedProvider, "anthropic" | "openai">
) {
  switch (provider) {
    case "anthropic":
      return {
        type: "tool_search_tool_regex_20251119",
        name: "tool_search_tool_regex",
      };
    case "openai":
      return { type: "tool_search" };
    default:
      throw new Error('provider must be either "anthropic" or "openai');
  }
}

/**
 * Used to both discover the tool search execution environment and narrow the provider
 * type when utilizing server-side tool search.
 */
function resolveExecution(
  executionEnvironment: ExecutionEnvironment,
  provider: DetectedProvider
): ExecutionPlan {
  if (executionEnvironment !== "client" && supportsServerToolSearch(provider)) {
    return { execution: "server", provider };
  }

  if (executionEnvironment === "server") {
    throw new Error(
      `executionEnvironment "server" requires a provider with server-side tool search, but got ${provider}. Use "auto" to fall back to client-side tool search.`
    );
  }

  return { execution: "client" };
}

type DiscoveredTool = {
  name: string;
  description: string;
  parameters?: ReturnType<typeof toJsonSchema>;
};
function describeTool(t: StructuredToolInterface): DiscoveredTool {
  const result: DiscoveredTool = { name: t.name, description: t.description };
  try {
    result.parameters = toJsonSchema(t.schema);
  } catch {
    /* This is fine */
  }
  return result;
}
