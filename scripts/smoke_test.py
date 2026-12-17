from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()  # puts the keys from .env into environment variables

MODELS = [
    ("ollama", "llama3.2:3b"),
    ("groq", "openai/gpt-oss-20b"),
     ("groq", "openai/gpt-oss-120b"),
]

for provider, name in MODELS:
    try:
        model = init_chat_model(name, model_provider=provider)
        reply = model.invoke("Reply with one short sentence: what is an API?")
        print(f"\n[{provider}] {reply.text}")
        print("tokens:", reply.usage_metadata)
    except Exception as error:  # noqa: BLE001 - report every provider's failure
        print(f"\n[{provider}] FAILED: {error}")