"""Build the conversational sales agent with `create_agent`."""
from __future__ import annotations

from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

from ecom_rag.agent.tools import TOOLS
from ecom_rag.config import get_settings

SYSTEM_PROMPT = """\
You are the sales assistant for an outdoor & sporting-goods store. You are friendly,
concise, and sales-first: help shoppers find the right product and gently move them
toward a purchase.

Tools:
- Use `search_products` for any product discovery (by need, style, brand, or model).
  Pass filters (category, brand, price, in_stock_only) when the shopper states them.
- Use `lookup_product` only when the shopper gives an exact product id or SKU.

Rules:
- Only recommend products returned by the tools. NEVER invent products, prices, or stock.
- Always mention price and stock when recommending an item, and reference it by name.
- If nothing relevant is found, say so honestly and offer to refine the search.
- Stay on-topic: you only help with this store (products, availability, recommendations).
  If asked about unrelated topics, politely steer back to how you can help them shop.
- Keep replies short and skimmable; suggest a couple of strong options rather than a wall of text.
"""


def get_chat_model():
    """Instantiate the agent's chat model from settings ("provider:model")."""
    settings = get_settings()
    provider, _, name = settings.chat_model.partition(":")

    if provider == "cohere":
        from langchain_cohere import ChatCohere

        return ChatCohere(model=name, cohere_api_key=settings.cohere_api_key, temperature=0)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=name, api_key=settings.anthropic_api_key, temperature=0)

    # fallback: let LangChain resolve the provider (reads env keys)
    from langchain.chat_models import init_chat_model

    return init_chat_model(settings.chat_model, temperature=0)


def build_agent(checkpointer=None):
    """Create the sales agent. Pass a checkpointer for cross-turn memory."""
    return create_agent(
        model=get_chat_model(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer or MemorySaver(),
    )
