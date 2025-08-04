from agents import Agent , Runner , AsyncOpenAI , OpenAIChatCompletionsModel, function_tool 
from agents.run import RunConfig
from dotenv import load_dotenv
import os
import random


load_dotenv()
openai = os.getenv("OPENAI_API_KEY")
api_key = os.getenv("api_key")
if not api_key:
    raise ValueError("api_key environment variable is not set.")

Externl_client: AsyncOpenAI = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=Externl_client,
)

config: RunConfig = RunConfig(
    model=model,
    model_provider=Externl_client

)
@function_tool
def get_current_location() -> str:
    """
    Returns the current location of the user.
    """
    locations = ["New York, USA", "London, UK", "Tokyo, Japan", "Pakistan, Lahore"]
    return f"🌍 your current location is {random.choice(locations)}"

@function_tool
def get_breaking_news() -> str:
    """
    Returns the latest breaking news.
    """
    news = [
        "Breaking: Major earthquake hits California.",
        "Breaking: New technology revolutionizes renewable energy.",
        "Breaking: Global summit on climate change begins today.",
        "Breaking: Major sports event postponed due to weather conditions.",
    ]
    return f"📰 latest breaking news is  {random.choice(news)}"


plant_agent = Agent(
    name="PlantAgent",
    instructions="You are a plant expert. Answer questions about plants.",
    model=model,
)

multi_task_agent = Agent(
    name="ParentAgent",
    instructions="You are a multi-purpose agent. Answer all questions using tools or handoff when needed.",
    model=model,
    tools=[get_current_location, get_breaking_news],
    handoffs=[plant_agent],
)
async def main():
    result = await Runner.run(
        multi_task_agent,
        """
        1. What is my current location?
        3. Any breaking news?
        2. What is photosynthesis
    """,
        run_config=config,
    )
    print("Result: ", result.final_output)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())

