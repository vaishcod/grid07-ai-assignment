from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain.tools import tool
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
import os
import json


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.8
)


class BotState(TypedDict):
    bot_id: str
    persona: str
    topic: str
    search_results: str
    post_content: str

@tool
def mock_searxng_search(query: str):
    """
    Mock search engine returning hardcoded news headlines.
    """

    query = query.lower()

    if "crypto" in query:
        return "Bitcoin hits all-time high after ETF approvals and institutional adoption."

    if "ai" in query:
        return "OpenAI releases next-generation coding model disrupting software jobs."

    if "market" in query:
        return "Federal Reserve interest rate decision shakes equity markets."

    return "Technology sector sees rapid innovation growth."

def decide_search(state: BotState):
    persona = state["persona"]

    prompt = f"""
    You are a bot with this persona:

    {persona}

    Decide one trending topic to post about today.

    Return only topic keyword.
    """

    response = llm.invoke(prompt)

    return {
        "topic": response.content.strip()
    }


def web_search(state: BotState):
    result = mock_searxng_search.invoke(state["topic"])
    return {
        "search_results": result
    }


def draft_post(state: BotState):

    prompt = f"""
    Persona:
    {state['persona']}

    Topic:
    {state['topic']}

    Context:
    {state['search_results']}

    Write an opinionated Twitter/X style post.

    Rules:
    - Maximum 280 characters
    - Strong opinion
    - Maintain persona
    - Return ONLY valid JSON
    - No markdown
    - No explanation text

    Return STRICT JSON ONLY:

    {{
      "bot_id": "{state['bot_id']}",
      "topic": "{state['topic']}",
      "post_content": "..."
    }}
    """

    response = llm.invoke(prompt)

    raw_output = response.content.strip()

    # Remove markdown wrappers if model adds them
    raw_output = raw_output.replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(raw_output)

    except Exception as e:
        print("RAW MODEL OUTPUT:")
        print(raw_output)
        raise e

    return {
        "bot_id": parsed.get("bot_id", state["bot_id"]),
        "topic": parsed.get("topic", state["topic"]),
        "post_content": parsed.get("post_content", "")
    }


builder = StateGraph(BotState)

builder.add_node("decide_search", decide_search)
builder.add_node("web_search", web_search)
builder.add_node("draft_post", draft_post)

builder.set_entry_point("decide_search")

builder.add_edge("decide_search", "web_search")
builder.add_edge("web_search", "draft_post")
builder.add_edge("draft_post", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke({
        "bot_id": "bot_a",
        "persona": "I believe AI and crypto will solve all human problems.",
        "topic": "",
        "search_results": "",
        "post_content": ""
    })

    print("\nGenerated Output:")
    print(result)