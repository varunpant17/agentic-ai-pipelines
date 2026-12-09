"""Setup check:  python -m common

Verifies your .env, then makes ONE tiny chat request and ONE embedding request.
Run this first; if it passes, every project can reach Gemini.
"""
from common.config import ConfigError, get_settings


def main() -> int:
    try:
        settings = get_settings()
    except ConfigError as e:
        print(f"❌ {e}")
        return 1
    print(f"Chat model : {settings.model}\nEmbed model: {settings.embed_model}")

    from common.llm import GeminiLLM
    llm = GeminiLLM(settings)
    try:
        reply = llm.chat([{"role": "user", "content": "Say hello in exactly three words."}])
        print(f"✅ chat  -> {reply.text!r}")
        vectors = llm.embed(["hello world"])
        print(f"✅ embed -> vector of {vectors.shape[1]} numbers")
    except Exception as e:  # show the real reason plus a hint
        message = str(e)
        print(f"❌ request failed: {message[:300]}")
        if "401" in message or "API key" in message or "API_KEY_INVALID" in message:
            print("→ The key was rejected: check GEMINI_API_KEY in .env")
        elif "404" in message:
            print("→ Model not available to your key: change GEMINI_MODEL in .env")
        elif "429" in message:
            print("→ Rate limit / quota: wait a minute and try again")
        return 1
    print(f"\nAll good. {llm.usage.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
