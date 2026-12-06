from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from typing import List
from pydantic import BaseModel, Field


class Source(BaseModel):
    """
        Schema for a source used by the agent
    """

    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """
        Schema for agent response with answer and sources
    """

    answer:str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=List, description="The list of sources used to generate the answer")

load_dotenv()

llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        max_retries=2,
)

tools = [TavilySearch()]
agent = create_agent(
    model=llm, 
    tools=tools, 
    response_format=AgentResponse,
    system_prompt= "you're an assistant that can answer questions by relying on tools to search the internet. If the first result of a search doesn't include what you're looking for, continue looking for other results until the 3rd one, after which you should try to refine your search prompt")

    
def main() -> None:
    query = "Look for 3 software engineer job posts on LinkedIn in the Bay Area and give me their title, company, and location"
    result = agent.invoke({"messages": HumanMessage(content=query)})
    print(result["messages"][-1].text)

if __name__ == "__main__":
    main()

