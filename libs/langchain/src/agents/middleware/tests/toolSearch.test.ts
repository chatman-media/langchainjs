/* oxlint-disable @typescript-eslint/no-explicit-any */
import { describe, it, expect, vi } from "vitest";
import { z } from "zod/v3";
import { tool } from "@langchain/core/tools";
import { HumanMessage, AIMessage, ToolMessage } from "@langchain/core/messages";

import { toolSearchMiddleware, deferredToolGroup } from "../toolSearch.js";
import { createAgent } from "../../index.js";
import { FakeToolCallingChatModel } from "../../tests/utils.js";

/** A small catalog of tools used across the client-path tests. */
function makeTools() {
  const getWeatherMock = vi.fn(
    async ({ location }: { location: string }) => `Sunny in ${location}`
  );
  const getWeather = tool(getWeatherMock, {
    name: "get_weather",
    description: "Get the current weather forecast for a location",
    schema: z.object({ location: z.string() }),
  });

  const sendEmailMock = vi.fn(async () => "sent");
  const sendEmail = tool(sendEmailMock, {
    name: "send_email",
    description: "Send an email to a recipient",
    schema: z.object({ to: z.string(), body: z.string() }),
  });

  const bookHotelMock = vi.fn(async () => "booked");
  const bookHotel = tool(bookHotelMock, {
    name: "book_hotel",
    description: "Reserve a hotel room for a set of dates",
    schema: z.object({ city: z.string() }),
  });

  return {
    getWeather,
    getWeatherMock,
    sendEmail,
    sendEmailMock,
    bookHotel,
    bookHotelMock,
  };
}

/** Pull the `search_tools` ToolMessage payload out of a result's messages. */
function searchResult(result: any): { tools: { name: string }[] } | undefined {
  const msg = result.messages.find(
    (m: any) => m instanceof ToolMessage && m.name === "search_tools"
  );
  return msg ? JSON.parse(msg.content as string) : undefined;
}

describe("deferredToolGroup", () => {
  it("marks each tool as deferred via extras.defer_loading", () => {
    const { getWeather, sendEmail } = makeTools();
    const group = deferredToolGroup([getWeather, sendEmail]);

    expect(group).toHaveLength(2);
    for (const t of group) {
      expect((t as any).extras?.defer_loading).toBe(true);
    }
  });

  it("preserves any pre-existing extras", () => {
    const { getWeather } = makeTools();
    (getWeather as any).extras = { foo: "bar" };
    deferredToolGroup([getWeather]);

    expect((getWeather as any).extras).toEqual({
      foo: "bar",
      defer_loading: true,
    });
  });
});

describe("toolSearchMiddleware", () => {
  it("passes through unchanged when there are no deferred tools", async () => {
    const { getWeather } = makeTools();
    const model = new FakeToolCallingChatModel({
      responses: [new AIMessage("hello")],
    });

    const agent = createAgent({
      model,
      tools: [getWeather], // not deferred
      middleware: [toolSearchMiddleware()],
    });

    const result = await agent.invoke({
      messages: [new HumanMessage("hi")],
    });

    expect((result.messages.at(-1) as AIMessage).content).toBe("hello");
    expect((result as any).loadedTools).toEqual([]);
  });

  it("validates executionEnvironment up-front, even with no deferred tools", async () => {
    const { getWeather } = makeTools();
    const model = new FakeToolCallingChatModel({
      responses: [new AIMessage("never reached")],
    });

    // No deferred tools to search, but "server" on an unsupported provider must
    // still fail fast rather than silently passing through.
    const agent = createAgent({
      model,
      tools: [getWeather],
      middleware: [toolSearchMiddleware({ executionEnvironment: "server" })],
    });

    await expect(
      agent.invoke({ messages: [new HumanMessage("weather?")] })
    ).rejects.toThrow(/server-side tool search/);
  });

  it("discovers, loads, and calls a deferred tool (client path)", async () => {
    const { getWeather, getWeatherMock, sendEmail, bookHotel } = makeTools();
    const model = new FakeToolCallingChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [
            { id: "s1", name: "search_tools", args: { query: "weather" } },
          ],
        }),
        new AIMessage({
          content: "",
          tool_calls: [
            { id: "w1", name: "get_weather", args: { location: "SF" } },
          ],
        }),
        new AIMessage("It's sunny in SF"),
      ],
    });

    const agent = createAgent({
      model,
      tools: deferredToolGroup([getWeather, sendEmail, bookHotel]),
      middleware: [
        toolSearchMiddleware({
          // deterministic searcher
          toolSearcher: (_q, candidates) =>
            candidates.filter((c) => c.name === "get_weather"),
        }),
      ],
    });

    const result = await agent.invoke({
      messages: [new HumanMessage("what's the weather in SF?")],
    });

    // the discovered tool was actually executed
    expect(getWeatherMock).toHaveBeenCalledTimes(1);
    // it was recorded in persistent state
    expect((result as any).loadedTools).toEqual([
      expect.objectContaining({ toolName: "get_weather" }),
    ]);
    // and the search returned it to the model
    expect(searchResult(result)?.tools.map((t) => t.name)).toEqual([
      "get_weather",
    ]);
    expect((result.messages.at(-1) as AIMessage).content).toBe(
      "It's sunny in SF"
    );
  });

  it("ranks and filters deferred tools with BM25", async () => {
    const { getWeather, sendEmail, bookHotel } = makeTools();
    const model = new FakeToolCallingChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [
            {
              id: "s1",
              name: "search_tools",
              args: { query: "weather forecast" },
            },
          ],
        }),
        new AIMessage("done"),
      ],
    });

    const agent = createAgent({
      model,
      tools: deferredToolGroup([getWeather, sendEmail, bookHotel]),
      middleware: [toolSearchMiddleware()],
    });

    const result = await agent.invoke({
      messages: [new HumanMessage("weather?")],
    });

    const names = searchResult(result)?.tools.map((t) => t.name);

    // BM25 surfaces the weather tool and filters out zero-score tools
    expect(names).toContain("get_weather");
    expect(names).not.toContain("book_hotel");
  });

  it("write-time prunes loadedTools to maxLoadedTools", async () => {
    const { getWeather, sendEmail, bookHotel } = makeTools();
    const model = new FakeToolCallingChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [
            { id: "s1", name: "search_tools", args: { query: "anything" } },
          ],
        }),
        new AIMessage("done"),
      ],
    });

    const agent = createAgent({
      model,
      tools: deferredToolGroup([getWeather, sendEmail, bookHotel]),
      middleware: [
        toolSearchMiddleware({
          maxLoadedTools: 1,
          // discover more tools than the cap in a single search
          toolSearcher: (_q, candidates) => candidates,
        }),
      ],
    });

    const result = await agent.invoke({
      messages: [new HumanMessage("load some tools")],
    });

    expect((result as any).loadedTools).toHaveLength(1);
  });

  it("returns a recoverable error when search_tools is called without a query", async () => {
    const { getWeather, sendEmail } = makeTools();
    const model = new FakeToolCallingChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [{ id: "s1", name: "search_tools", args: {} }],
        }),
        new AIMessage("recovered"),
      ],
    });

    const agent = createAgent({
      model,
      tools: deferredToolGroup([getWeather, sendEmail]),
      middleware: [toolSearchMiddleware()],
    });

    const result = await agent.invoke({
      messages: [new HumanMessage("find me something")],
    });

    const toolMsg = result.messages.find(
      (m): m is ToolMessage =>
        m instanceof ToolMessage && m.name === "search_tools"
    );

    expect(toolMsg?.status).toBe("error");
    expect(toolMsg?.content).toMatch(/query/);

    // nothing was loaded off the back of a malformed call
    expect((result as any).loadedTools).toEqual([]);
  });

  describe("client execution path", () => {
    it("forwards non-deferred + already-loaded tools + the search tool, hiding unloaded ones", async () => {
      const { getWeather, sendEmail, bookHotel } = makeTools();
      // get_weather: non-deferred (always visible)
      // send_email + book_hotel: deferred; send_email already loaded, book_hotel not
      const tools = [getWeather, ...deferredToolGroup([sendEmail, bookHotel])];
      const handler = vi.fn(async (_req: any) => new AIMessage("ok"));
      const request = {
        model: { getName: () => "fake" }, // unrecognized provider -> client path
        tools,
        runtime: { context: {} },
        state: {
          loadedTools: [{ toolName: "send_email", lastUsedTurn: 0 }],
          messages: [],
        },
      } as any;

      const mw = toolSearchMiddleware();
      await mw.wrapModelCall!(request, handler);

      const names = handler.mock.calls[0][0].tools.map((t: any) => t.name);
      // all three kinds reach the model together: non-deferred, loaded, search tool
      expect(names).toEqual(
        expect.arrayContaining(["get_weather", "send_email", "search_tools"])
      );
      
      // ...and the unloaded deferred tool stays hidden
      expect(names).not.toContain("book_hotel");
      expect(names).toHaveLength(3);
    });
  });

  describe("server execution path", () => {
    function forwardedTools(modelName: string) {
      const { getWeather } = makeTools();
      const tools = deferredToolGroup([getWeather]);
      const handler = vi.fn(async (_req: any) => new AIMessage("ok"));
      const request = {
        model: { getName: () => modelName },
        tools,
        runtime: { context: {} },
        state: { loadedTools: [], messages: [] },
      } as any;

      // default executionEnvironment "auto" must resolve to server for a
      // supported provider
      const mw = toolSearchMiddleware();
      return {
        run: () => mw.wrapModelCall!(request, handler),
        handler,
        getWeather,
      };
    }

    it("injects Anthropic's native tool-search tool and forwards all tools", async () => {
      const { run, handler, getWeather } = forwardedTools("ChatAnthropic");
      await run();

      expect(handler).toHaveBeenCalledTimes(1);
      const tools = handler.mock.calls[0][0].tools;
      expect(tools).toContainEqual({
        type: "tool_search_tool_regex_20251119",
        name: "tool_search_tool_regex",
      });

      // deferred tools are forwarded untouched — server-side search needs them all
      expect(tools).toContain(getWeather);
    });

    it("injects OpenAI'This s native tool-search tool", async () => {
      const { run, handler } = forwardedTools("ChatOpenAI");
      await run();

      expect(handler.mock.calls[0][0].tools).toContainEqual({
        type: "tool_search",
      });
    });
  });
});
