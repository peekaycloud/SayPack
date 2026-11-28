import {
  ASSESSMENT_JSON_SCHEMA,
  AUDIO_TOKENS_PER_SECOND,
  INTERPRETATION_JSON_SCHEMA,
  MAX_OUTPUT_TOKENS,
  type AiProvider,
  type AssessInput,
  type InterpretInput,
  type InterpretResult,
  type ProviderUsage,
} from "@/domain/ai";
import { ASSESS_PROMPT, SYSTEM_PROMPT } from "./prompt";

/**
 * OpenAI-compatible Chat Completions, plus the audio transcriptions endpoint.
 * The API key stays on the server. Point OPENAI_BASE_URL at OpenAI or any server
 * that speaks the same two routes. Voice clips are WebM/Opus, which chat audio
 * input does not accept, so a clip is transcribed and the transcript is interpreted as text.
 */
export class OpenAIProvider implements AiProvider {
  readonly name = "openai";
  readonly overheadChars = SYSTEM_PROMPT.length + 2000;
  readonly assessOverheadChars = ASSESS_PROMPT.length + 2000;
  private readonly baseUrl: string;

  constructor(
    private readonly apiKey: string,
    readonly model: string,
    baseUrl: string,
    private readonly transcribeModel: string,
  ) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  async interpret(input: InterpretInput): Promise<InterpretResult> {
    let text = input.text ?? "";
    let audioTokens = 0;
    if (input.audio) {
      const transcribed = await this.transcribe(input.audio, input.signal);
      if (transcribed.kind !== "ok") return transcribed.result;
      audioTokens = transcribed.audioTokens;
      text = transcribed.text;
      if (!text.trim()) {
        return {
          kind: "ok",
          raw: {
            transcript: "",
            intent: "clarify",
            question: "I didn't catch that. Please say the command again.",
          },
          usage: { inputTokens: audioTokens, audioTokens, outputTokens: 0 },
        };
      }
    }
    const result = await this.chat(
      SYSTEM_PROMPT,
      [{ type: "text", text: `Context:\n${input.context}\n\nThe mover's command: ${text}` }],
      "interpretation",
      INTERPRETATION_JSON_SCHEMA,
      input.signal,
    );
    return combine(result, audioTokens);
  }

  async assessDamage(input: AssessInput): Promise<InterpretResult> {
    const parts: Record<string, unknown>[] = [
      {
        type: "text",
        text: `Item: ${input.itemDescription ?? "(not identified yet)"}\nMover's report: ${input.report}`,
      },
    ];
    if (input.baseline) {
      parts.push({ type: "text", text: "BASELINE photo, taken before packing:" });
      parts.push(imagePart(input.baseline.bytes, input.baseline.mimeType));
    }
    input.photos.forEach((photo, i) => {
      parts.push({ type: "text", text: `DAMAGE photo ${i + 1} of ${input.photos.length}:` });
      parts.push(imagePart(photo.bytes, photo.mimeType));
    });
    return this.chat(ASSESS_PROMPT, parts, "damage_assessment", ASSESSMENT_JSON_SCHEMA, input.signal);
  }

  private async transcribe(
    audio: { bytes: Uint8Array; mimeType: string; seconds: number },
    signal: AbortSignal,
  ): Promise<{ kind: "ok"; text: string; audioTokens: number } | { kind: "error"; result: InterpretResult }> {
    const form = new FormData();
    form.append("file", new Blob([Buffer.from(audio.bytes)], { type: audio.mimeType }), filenameFor(audio.mimeType));
    form.append("model", this.transcribeModel);
    form.append("response_format", "json");

    const response = await this.post(`${this.baseUrl}/audio/transcriptions`, form, signal);
    if (response.kind !== "http") return { kind: "error", result: response };
    const body = response.body as { text?: unknown; usage?: { type?: string; seconds?: number } };
    const seconds = body.usage?.type === "duration" && typeof body.usage.seconds === "number" ? body.usage.seconds : audio.seconds;
    return {
      kind: "ok",
      text: typeof body.text === "string" ? body.text : "",
      audioTokens: Math.ceil(Math.max(seconds, 0) * AUDIO_TOKENS_PER_SECOND),
    };
  }

  private async chat(
    systemPrompt: string,
    parts: Record<string, unknown>[],
    schemaName: string,
    schema: object,
    signal: AbortSignal,
  ): Promise<InterpretResult> {
    const response = await this.post(
      `${this.baseUrl}/chat/completions`,
      JSON.stringify({
        model: this.model,
        temperature: 0,
        max_completion_tokens: MAX_OUTPUT_TOKENS,
        response_format: {
          type: "json_schema",
          json_schema: { name: schemaName, strict: true, schema: openAiSchema(schema) },
        },
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: parts },
        ],
      }),
      signal,
      { "content-type": "application/json" },
    );
    if (response.kind !== "http") return response;
    const body = response.body as {
      choices?: { message?: { content?: unknown } }[];
      usage?: { prompt_tokens?: number; completion_tokens?: number; input_tokens?: number; output_tokens?: number };
    };
    const usage = body.usage;
    const reported: ProviderUsage | null = usage
      ? {
          inputTokens: usage.prompt_tokens ?? usage.input_tokens ?? 0,
          audioTokens: 0,
          outputTokens: usage.completion_tokens ?? usage.output_tokens ?? 0,
        }
      : null;
    return { kind: "ok", raw: parseJson(messageText(body.choices?.[0]?.message?.content)), usage: reported };
  }

  private async post(
    url: string,
    body: BodyInit,
    signal: AbortSignal,
    extraHeaders: Record<string, string> = {},
  ): Promise<{ kind: "http"; body: unknown } | InterpretResult> {
    let response: Response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: { authorization: `Bearer ${this.apiKey}`, ...extraHeaders },
        body,
        signal,
      });
    } catch (error) {
      return { kind: "unknown", reason: error instanceof Error ? error.name : "network" };
    }
    if (!response.ok) {
      const retryAfter = Number(response.headers.get("retry-after")) || undefined;
      const detail = await response.text().catch(() => "");
      return { kind: "rejected", reason: `HTTP ${response.status}: ${detail.slice(0, 300)}`, retryAfterSeconds: retryAfter };
    }
    try {
      return { kind: "http", body: await response.json() };
    } catch {
      return { kind: "unknown", reason: "unreadable response" };
    }
  }
}

/** Strict structured outputs require every key, no extra keys, and null as its own branch. */
function openAiSchema(schema: object): object {
  const source = schema as { properties?: Record<string, Record<string, unknown>> };
  const properties: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(source.properties ?? {})) {
    const enums = value.enum;
    if (Array.isArray(enums) && enums.includes(null)) {
      const declared = Array.isArray(value.type) ? value.type.find((item) => item !== "null") : value.type;
      properties[key] = {
        ...(typeof value.description === "string" ? { description: value.description } : {}),
        anyOf: [{ type: declared ?? "string", enum: enums.filter((item) => item !== null) }, { type: "null" }],
      };
    } else {
      properties[key] = value;
    }
  }
  return { type: "object", properties, required: Object.keys(properties), additionalProperties: false };
}

function imagePart(bytes: Uint8Array, mimeType: string) {
  return {
    type: "image_url",
    image_url: { url: `data:${mimeType};base64,${Buffer.from(bytes).toString("base64")}`, detail: "high" },
  };
}

function filenameFor(mimeType: string) {
  if (mimeType.includes("ogg")) return "clip.ogg";
  if (mimeType.includes("mpeg") || mimeType.includes("mp3")) return "clip.mp3";
  if (mimeType.includes("wav")) return "clip.wav";
  return "clip.webm";
}

function messageText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => (part && typeof part === "object" && "text" in part ? String((part as { text?: unknown }).text ?? "") : ""))
    .join("");
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    const start = text.indexOf("{");
    const end = text.lastIndexOf("}");
    if (start >= 0 && end > start) {
      try {
        return JSON.parse(text.slice(start, end + 1));
      } catch {
        return null;
      }
    }
    return null;
  }
}

/** A chat failure after a successful transcription may already have been billed. */
function combine(result: InterpretResult, audioTokens: number): InterpretResult {
  if (audioTokens <= 0) return result;
  if (result.kind === "rejected") return { kind: "unknown", reason: result.reason };
  if (result.kind !== "ok" || !result.usage) return result;
  return {
    kind: "ok",
    raw: result.raw,
    usage: {
      inputTokens: result.usage.inputTokens + audioTokens,
      audioTokens,
      outputTokens: result.usage.outputTokens,
    },
  };
}
