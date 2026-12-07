import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()  # expects GROQ_API_KEY and TAVILY_API_KEY in .env


async def main():
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
    )

    client = MultiServerMCPClient(
        {
            "math": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(Path(__file__).parent / "local_mcp.py")],
            },
            "search": {
                "transport": "http",
                "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={os.environ['TAVILY_API_KEY']}",
            },
        }
    )

    tools = await client.get_tools()

    for tool in tools:
        print("Tool:", tool)
        input()

    agent = create_agent(
        llm,
        tools,
        system_prompt="""
            You are a helpful AI assistant.

            When a math calculation is required:
            - ALWAYS use the appropriate tool.
            - Do NOT write the answer yourself.
            """,
    )

    math_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Do a summation of 2, 4 and 3"}]}
    )

    search_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Give me details on Iran News"}]}
    )

    print("Math Response:", math_response)
    print("Search Response:", search_response)


if __name__ == "__main__":
    asyncio.run(main())
