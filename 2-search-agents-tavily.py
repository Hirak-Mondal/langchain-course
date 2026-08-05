import sys
from dotenv import load_dotenv
sys.stdout.reconfigure(encoding='utf-8')
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient
from typing import List
from pydantic import BaseModel, Field

load_dotenv()
tavily = TavilyClient()

class Source(BaseModel):
    """
    Schema for a source used by the agent
    """
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """
    Schema for agent response
    """
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list,  description="The list of sources used to generate the answer")

@tool
def search(query:str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search results
    """
    print(f"Searching for {query}")
    # return "Tokyo weather is sunny"/
    return tavily.search(query=query)

llm = ChatOllama(model="llama3.2", temperature=0)
tools= [search]
# agent= create_agent(model=llm, tools=tools)
agent= create_agent(model=llm, tools=tools, response_format=AgentResponse)
#note this AgentResponse will work in case of chatgpt format, not in case of ollama


def main():
    print("Hello from langchain-course search agents!")
    # result = agent.invoke({"messages":HumanMessage(content="Whats the weather in Kolkata")})
    result = agent.invoke({"messages":HumanMessage(content="Search for 3 job posting for an java engineer in the bangalore area")})
    print(result)



if __name__ == "__main__":
    main()
