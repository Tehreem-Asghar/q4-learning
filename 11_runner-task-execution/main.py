from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool  # type: ignore
from agents.run import RunConfig  # type: ignore
from dotenv import load_dotenv  # type: ignore
import os
import random
import rich # type: ignore

load_dotenv()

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
    model_provider=Externl_client,
    tracing_disabled=True,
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
    name="MultiTaskAgent",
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

    print("=" * 50)
    print("Result: ", result.last_agent.name)
    print("=" * 50)
    rich.print(result.new_items)
    print("=" * 50)
    print("Result: ", result.final_output)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())






# ✅ Task Breakdown:

# Exercise for you All
# result = Runner.run_sync(
#     agent,
#     """
#         1. What is my current location?
#         3. Any breaking news?
#         2. What is photosynthesis
#     """,
#     run_config=config
# )
# print('='*50)
# print("Result: ",result.last_agent.name)
# rich.print(result.new_items)
# print("Result: ",result.final_output)



# 1) Create two function call tools:

#       One tool should return our current location.

#       The second tool should return the breaking news.

# 2)  Create an agent:

#      Name the agent "Plant agent".

#      Ask this agent the question: "What is photosynthesis?".

# 3)  Now create another agent that includes:

#        A tools parameter (which includes the tools we created above),

#        A handoffs parameter (which includes the "Plant agent").

# 4) Finally, use rich.print(result.new_items) to:

#        Check the behavior/output of the agent after the conversation or execution.
