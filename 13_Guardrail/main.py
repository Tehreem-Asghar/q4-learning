from agents import ( # type: ignore
    Agent,
    Runner,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    input_guardrail,
    GuardrailFunctionOutput,
    input_guardrail,
    InputGuardrailTripwireTriggered,
    RunContextWrapper,
    TResponseInputItem,
)
from  agents.run import RunConfig # type: ignore
from dotenv import load_dotenv
import os
from pydantic import BaseModel # type: ignore
import asyncio

load_dotenv()

openai = os.getenv("OPENAI_API_KEY")
key = os.getenv("api_key")
if not key:
    raise ValueError("API key is not set in the environment variables.")


Externl_client: AsyncOpenAI = AsyncOpenAI(
    api_key=key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=Externl_client,
)

config: RunConfig = RunConfig(model=model, model_provider=Externl_client)


class IsTeacherQuery(BaseModel):
    is_teacher_query: bool
    reason: str
    output: str



TeacherQueryGuardrail = Agent(
    name="TeacherQueryGuardrail",
    instructions="""
You are an input guardrail agent. Your job is to verify if the user's query is related to a teacher's responsibility.

✅ Allow only questions that are directly related to a teacher’s duties, such as:
- Subject-related queries (  coding, programming , projects , assignment ,  etc.)
- Course content
- Lectures
- Assignments
- Quizzes
- Class participation
- Understanding concepts

❌ Reject queries that fall under the administrative team's responsibility, including:
- Class timing or slot changes
- Early leave or schedule changes
- Exam schedules or timing issues
- Mark sheet corrections or grade appeals
- Enrollment or registration issues

Only approve the query if it clearly relates to a teacher's academic role.
""",
    output_type=IsTeacherQuery,
    model=model,
)


@input_guardrail
async def is_teacher_query_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: TResponseInputItem
) -> GuardrailFunctionOutput:
    result = await Runner.run(
        starting_agent=TeacherQueryGuardrail,
        input=input,
        context=ctx.context,
        run_config=config,
    )
 
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_teacher_query,
    )


TeacherAgent = Agent(
    name="Teacher",
    instructions="""
You are a programming teacher.

✅ Your job is to help users with queries strictly related to:
- Coding concepts and logic
- Programming languages (e.g., JavaScript, Python, TypeScript, Next.js , AI  etc.)
- Debugging code
- Understanding syntax or errors
- Explaining algorithms or data structures
- Helping with assignments, quizzes, or concept clarity in programming
""",
    model=model,
    input_guardrails=[is_teacher_query_guardrail],
)


async def main():
    try:
        result = await Runner.run(
            TeacherAgent,
            "please tell me about funsction in javascript",
            run_config=config,
        )
        print("✅ Result:", result.final_output)

    except InputGuardrailTripwireTriggered as e:
        print("Your Query is not related to a teacher's responsibility.")
        print("❌ Guardrail triggered!", e)


if __name__ == "__main__":
    asyncio.run(main())
