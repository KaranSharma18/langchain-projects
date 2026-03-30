from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv()


class Source(BaseModel):
    url: str = Field(description="this is for the urls")


class AgentResponse(BaseModel):
    answer: str = Field(description="this is the answer field")
    sources: list[Source] = Field(
        default_factory=list, description="this is the list of sources field"
    )


@tool
def search(query: str) -> str:
    """Function to call the web search with the given query

    Args:
        query (str): query to search the web

    Returns:
        str: returns the result of web search
    """
    print(f"Searching for query: {query}")
    return "40 degree celcius is the current weather in tokyo"


def main() -> dict[str, Any] | Any:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    # structured_llm = llm.with_structured_output(AgentResponse)
    # tools = [search]
    tools = [TavilySearch()]
    agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)
    result = agent.invoke({"messages": [HumanMessage(content="WEATHER IN TOKYO")]})

    print(result)
    return result


if __name__ == "__main__":
    print(main())
