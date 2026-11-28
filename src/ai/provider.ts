import type { AiProvider } from "@/domain/ai";
import { MockProvider } from "./mock";
import { OpenAIProvider } from "./openai";

export const DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1";
export const DEFAULT_OPENAI_MODEL = "gpt-5.4-mini";
export const DEFAULT_OPENAI_TRANSCRIBE_MODEL = "gpt-transcribe";

/**
 * Real calls happen only when SAYPACK_AI_PROVIDER=openai and OPENAI_API_KEY are set.
 * OPENAI_BASE_URL can point at OpenAI or any server with the same chat and transcription routes.
 * Everything else uses the free mock.
 */
export function createProvider(env: Record<string, string | undefined> = process.env): AiProvider {
  if (env.SAYPACK_AI_PROVIDER === "gemini") {
    throw new Error(
      "SAYPACK_AI_PROVIDER=gemini has been removed. Set SAYPACK_AI_PROVIDER=openai, OPENAI_API_KEY, and optionally OPENAI_BASE_URL.",
    );
  }
  if (env.SAYPACK_AI_PROVIDER === "openai") {
    if (!env.OPENAI_API_KEY) throw new Error("SAYPACK_AI_PROVIDER=openai needs OPENAI_API_KEY in .env.local");
    return new OpenAIProvider(
      env.OPENAI_API_KEY,
      env.SAYPACK_OPENAI_MODEL || DEFAULT_OPENAI_MODEL,
      env.OPENAI_BASE_URL || DEFAULT_OPENAI_BASE_URL,
      env.SAYPACK_OPENAI_TRANSCRIBE_MODEL || DEFAULT_OPENAI_TRANSCRIBE_MODEL,
    );
  }
  return new MockProvider();
}
