import {
  type StructuredToolInterface,
} from "@langchain/core/tools";
import { createMiddleware } from "../middleware.js";
import type { LanguageModelLike } from "@langchain/core/language_models/base";
import type {
  ChatModelProvider,
  ConfigurableModel,
} from "../../chat_models/universal.js";

export type ToolSearchMiddlewareConfig = {};

type ServerSearchCapableProvider = Extract<
  ChatModelProvider,
  "anthropic" | "openai"
>;
type DetectedProvider = ServerSearchCapableProvider | "other";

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
export function toolSearchMiddleware() {
  return createMiddleware({
    name: "ToolSearch",
    wrapModelCall: (request, handler) => {
      const tools = request.tools ?? [];
      const provider = getModelProvider(request.model);

      if (!supportsProviderToolSearch(provider)) {
        throw new Error(
          `toolSearchMiddleware requires a provider with server-side tool search, but got ${provider}`
        );
      }

      const nativeSearchTool = createServerToolSearchTool(provider);
      return handler({ ...request, tools: [...tools, nativeSearchTool] });
    },
  });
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

function supportsProviderToolSearch(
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
        type: "tool_search_tool_bm25_20251119",
        name: "tool_search_tool_bm25",
      };
    case "openai":
      return { type: "tool_search" };
    default:
      throw new Error('provider must be either "anthropic" or "openai');
  }
}