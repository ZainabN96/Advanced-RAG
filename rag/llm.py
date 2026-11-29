"""Step 5: Final answer from the LLM (Groq or Claude).

The LLM only receives the re-ranked chunks and is instructed to answer ONLY
from them, citing sources as [1], [2].
If no API key is set, the retrieved context is returned instead of raising an
error, so the retrieval part can still be tested.

Keep API keys in the .env file (config.py loads it).
"""

import os

SYSTEM_PROMPT = (
    "You are a question-answering assistant for a document collection. "
    "Answer using only the numbered context passages provided. "
    "Cite the passages you used with plain ASCII square brackets, like [1] or [2]. "
    "If the context does not contain the answer, say that the documents do not cover it "
    "instead of guessing. Keep the answer concise."
)


def build_prompt(question: str, chunks) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {c.source})\n{c.text}" for i, c in enumerate(chunks, start=1)
    )
    return f"Context passages:\n\n{context}\n\nQuestion: {question}"


def no_llm(chunks, reason: str) -> str:
    top = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks, start=1))
    return f"(LLM available nahi: {reason})\nRetrieved context:\n\n{top}"


class GroqLLM:
    def __init__(self, model: str):
        import groq

        self.groq = groq
        self.model = model
        key = os.getenv("GROQ_API_KEY")
        self.client = groq.Groq(api_key=key) if key else None

    def answer(self, question: str, chunks) -> str:
        g = self.groq
        if self.client is None:
            return no_llm(chunks, "GROQ_API_KEY nahi mili (.env file mein add karein).")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(question, chunks)},
                ],
                temperature=0.1,
            )
        except g.AuthenticationError:
            return no_llm(chunks, "GROQ_API_KEY ghalat hai.")
        except g.NotFoundError:
            return no_llm(chunks, f"Groq par model '{self.model}' nahi mila; config.py mein GROQ_MODEL badlein.")
        except g.RateLimitError:
            return no_llm(chunks, "Groq rate limit lag gayi, thori der baad try karein.")
        except g.APIStatusError as e:
            return no_llm(chunks, f"Groq API error {e.status_code}: {e.message}")
        except g.APIConnectionError:
            return no_llm(chunks, "Internet / Groq API se connection nahi ho saka.")
        return response.choices[0].message.content.strip()


class ClaudeLLM:
    def __init__(self, model: str):
        import anthropic

        self.anthropic = anthropic
        self.model = model
        self.client = anthropic.Anthropic()

    def answer(self, question: str, chunks) -> str:
        a = self.anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_prompt(question, chunks)}],
                output_config={"effort": "medium"},
                # on a safety refusal the API retries on a fallback model by itself
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except (a.AuthenticationError, TypeError):
            # TypeError: the SDK found no credentials at all (ANTHROPIC_API_KEY not set)
            return no_llm(chunks, "ANTHROPIC_API_KEY nahi mili ya ghalat hai (.env file mein add karein).")
        except a.RateLimitError:
            return no_llm(chunks, "Rate limit lag gayi, thori der baad try karein.")
        except a.APIStatusError as e:
            return no_llm(chunks, f"API error {e.status_code}: {e.message}")
        except a.APIConnectionError:
            return no_llm(chunks, "Internet / API se connection nahi ho saka.")

        if response.stop_reason == "refusal":
            return "Model ne is sawal ka jawab dene se inkaar kar diya."
        return "".join(b.text for b in response.content if b.type == "text").strip()


def make_llm(provider: str, groq_model: str, claude_model: str):
    if provider == "groq":
        return GroqLLM(groq_model)
    if provider == "claude":
        return ClaudeLLM(claude_model)
    raise ValueError(f"LLM_PROVIDER '{provider}' samajh nahi aaya; 'groq' ya 'claude' likhein.")
