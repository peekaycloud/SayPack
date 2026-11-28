import { afterEach, describe, expect, it, vi } from "vitest";
import { AUDIO_TOKENS_PER_SECOND } from "@/domain/ai";
import { createProvider } from "./provider";
import { OpenAIProvider } from "./openai";

const signal = AbortSignal.timeout(5_000);

function provider() {
  return new OpenAIProvider("test-key", "gpt-5.4-mini", "https://example.test/v1/", "gpt-transcribe");
}

function jsonResponse(body: unknown, status = 200, headers?: HeadersInit) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...headers } });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("OpenAI-compatible provider", () => {
  it("sends a typed command as a strict chat completion", async () => {
    const requests: { url: string; init: RequestInit }[] = [];
    vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
      requests.push({ url, init });
      return jsonResponse({
        choices: [{ message: { content: JSON.stringify({ transcript: "Blue vase", intent: "record_item" }) } }],
        usage: { prompt_tokens: 40, completion_tokens: 12 },
      });
    });

    const result = await provider().interpret({ text: "Blue vase", context: "Active box: A.", signal });
    expect(result).toMatchObject({
      kind: "ok",
      raw: { transcript: "Blue vase", intent: "record_item" },
      usage: { inputTokens: 40, audioTokens: 0, outputTokens: 12 },
    });
    expect(requests).toHaveLength(1);
    expect(requests[0].url).toBe("https://example.test/v1/chat/completions");
    expect(requests[0].init.headers).toMatchObject({ authorization: "Bearer test-key", "content-type": "application/json" });
    const body = JSON.parse(String(requests[0].init.body));
    expect(body.model).toBe("gpt-5.4-mini");
    expect(body.temperature).toBe(0);
    expect(body.response_format.json_schema.strict).toBe(true);
    expect(body.response_format.json_schema.schema.additionalProperties).toBe(false);
    expect(body.response_format.json_schema.schema.required).toContain("description");
    expect(body.response_format.json_schema.schema.properties.condition.anyOf[1]).toEqual({ type: "null" });
    expect(body.messages[1].content[0].text).toContain("Blue vase");
  });

  it("transcribes a voice clip, then interprets the transcript", async () => {
    const requests: { url: string; init: RequestInit }[] = [];
    vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
      requests.push({ url, init });
      if (String(url).endsWith("/audio/transcriptions")) {
        return jsonResponse({ text: "Blue vase, box A", usage: { type: "duration", seconds: 4 } });
      }
      return jsonResponse({
        choices: [{ message: { content: '{"transcript":"Blue vase, box A","intent":"record_item"}' } }],
        usage: { prompt_tokens: 80, completion_tokens: 20 },
      });
    });

    const result = await provider().interpret({
      audio: { bytes: Uint8Array.from([1, 2, 3]), mimeType: "audio/webm", seconds: 5 },
      context: "Active box: A.",
      signal,
    });
    const audioTokens = Math.ceil(4 * AUDIO_TOKENS_PER_SECOND);
    expect(result).toMatchObject({
      kind: "ok",
      usage: { inputTokens: 80 + audioTokens, audioTokens, outputTokens: 20 },
    });
    expect(requests[0].url).toBe("https://example.test/v1/audio/transcriptions");
    const form = requests[0].init.body as FormData;
    expect(form.get("model")).toBe("gpt-transcribe");
    expect((form.get("file") as File).name).toBe("clip.webm");
    const chat = JSON.parse(String(requests[1].init.body));
    expect(chat.messages[1].content[0].text).toContain("Blue vase, box A");
    expect(JSON.stringify(chat)).not.toContain("input_audio");
  });

  it("asks for a repeat when the clip transcribes to silence", async () => {
    vi.stubGlobal("fetch", async () => jsonResponse({ text: "   ", usage: { type: "duration", seconds: 1 } }));
    const result = await provider().interpret({
      audio: { bytes: Uint8Array.from([1]), mimeType: "audio/ogg", seconds: 1 },
      context: "Active box: A.",
      signal,
    });
    expect(result).toMatchObject({ kind: "ok", raw: { intent: "clarify" } });
  });

  it("sends damage photos as data URLs", async () => {
    let body: { messages: { content: { type: string; image_url?: { url: string; detail: string } }[] }[] } | undefined;
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      body = JSON.parse(String(init.body));
      return jsonResponse({
        choices: [{ message: { content: '{"verdict":"inconclusive","summary":"Too dark.","observations":[],"matches_report":"unclear"}' } }],
        usage: { prompt_tokens: 500, completion_tokens: 30 },
      });
    });
    const bytes = Uint8Array.from([9, 9]);
    const result = await provider().assessDamage({
      photos: [{ bytes, mimeType: "image/jpeg" }],
      baseline: { bytes, mimeType: "image/png" },
      itemDescription: "Vase",
      report: "Crack on the rim",
      signal,
    });
    expect(result.kind).toBe("ok");
    const parts = body!.messages[1].content;
    const images = parts.filter((part) => part.type === "image_url");
    expect(images).toHaveLength(2);
    expect(images[0].image_url?.url.startsWith("data:image/png;base64,")).toBe(true);
    expect(images[0].image_url?.detail).toBe("high");
    expect(images[1].image_url?.url.startsWith("data:image/jpeg;base64,")).toBe(true);
  });

  it("reports an HTTP error as rejected and a network failure as unknown", async () => {
    vi.stubGlobal("fetch", async () => new Response("nope", { status: 429, headers: { "retry-after": "3" } }));
    const rejected = await provider().interpret({ text: "Blue vase", context: "Active box: A.", signal });
    expect(rejected).toMatchObject({ kind: "rejected", retryAfterSeconds: 3 });

    vi.stubGlobal("fetch", async () => {
      throw new TypeError("fetch failed");
    });
    const unknown = await provider().interpret({ text: "Blue vase", context: "Active box: A.", signal });
    expect(unknown).toMatchObject({ kind: "unknown", reason: "TypeError" });
  });

  it("keeps a voice call uncertain when transcription succeeded and chat failed", async () => {
    vi.stubGlobal("fetch", async (url: string) => {
      if (String(url).endsWith("/audio/transcriptions")) return jsonResponse({ text: "Blue vase" });
      return new Response("down", { status: 500 });
    });
    const result = await provider().interpret({
      audio: { bytes: Uint8Array.from([1]), mimeType: "audio/webm", seconds: 2 },
      context: "Active box: A.",
      signal,
    });
    expect(result.kind).toBe("unknown");
  });
});

describe("createProvider", () => {
  it("uses the mock unless openai is selected", () => {
    expect(createProvider({}).name).toBe("mock");
    expect(() => createProvider({ SAYPACK_AI_PROVIDER: "openai" })).toThrow(/OPENAI_API_KEY/);
    expect(() => createProvider({ SAYPACK_AI_PROVIDER: "gemini", GEMINI_API_KEY: "x" })).toThrow(/has been removed/);
    const live = createProvider({
      SAYPACK_AI_PROVIDER: "openai",
      OPENAI_API_KEY: "sk-test",
      OPENAI_BASE_URL: "https://gateway.example/v1",
      SAYPACK_OPENAI_MODEL: "gpt-4o-mini",
    });
    expect(live).toMatchObject({ name: "openai", model: "gpt-4o-mini" });
  });
});
