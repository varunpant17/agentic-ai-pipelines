"""Run a project's main() and turn common failures into one clear sentence instead of a stack trace."""
from __future__ import annotations

from typing import Callable

from common.config import ConfigError


def run(main: Callable[[], int | None]) -> None:
    import openai

    hints = [
        (ConfigError, None),
        (openai.AuthenticationError, "Gemini rejected the key: check GEMINI_API_KEY in .env"),
        (openai.PermissionDeniedError, "Gemini rejected the key: check GEMINI_API_KEY in .env"),
        (openai.NotFoundError, "Model not available to your key: change GEMINI_MODEL in .env"),
        (openai.RateLimitError, "Rate limit / quota reached (free tier): wait a minute and run it again"),
        (openai.InternalServerError, "Gemini is overloaded or failing (5xx) after several retries: try again in a few minutes"),
        # APITimeoutError is a SUBCLASS of APIConnectionError, so it must come first or it never matches.
        (openai.APITimeoutError, "Gemini took too long to answer: run it again"),
        (openai.APIConnectionError, "Could not reach Gemini: check your internet connection"),
    ]
    try:
        code = main()
    except KeyboardInterrupt:
        print("\nStopped.")
        code = 130
    except Exception as e:
        if isinstance(e, openai.RateLimitError) and "PerDay" in str(e):
            print("\n❌ The free DAILY Gemini quota is used up: continue tomorrow (or use another model in .env)")
            raise SystemExit(1) from None
        for error_type, hint in hints:
            if isinstance(e, error_type):
                print(f"\n❌ {hint or e}")
                if hint:
                    print(f"   details: {str(e)[:300]}")
                raise SystemExit(1) from None
        raise
    raise SystemExit(code or 0)
