import sys
from dotenv import load_dotenv
sys.stdout.reconfigure(encoding='utf-8')
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient

load_dotenv()
tavily = TavilyClient()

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
agent= create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course search agents!")
    # result = agent.invoke({"messages":HumanMessage(content="Whats the weather in Kolkata")})
    result = agent.invoke({"messages":HumanMessage(content="Search for 3 job posting for an java engineer in the bangalore area")})
    print(result)



if __name__ == "__main__":
    main()
