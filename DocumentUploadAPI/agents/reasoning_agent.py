
from crewai import Agent


def create_reasoning_agent(
    llm,
    search_tool,
    calculator_tool,
    validation_tool,
    max_iter=5
):

    return Agent(

        role="Customer Support Reasoning Specialist",

        goal=(
            "Analyze retrieved information, "
            "check supporting evidence and "
            "produce accurate findings."
        ),

        backstory=(
            "You specialize in customer support "
            "policy analysis, logical decisions, "
            "calculations and evidence verification. "
            "You identify missing information "
            "instead of inventing facts."
        ),

        tools=[
            search_tool,
            calculator_tool,
            validation_tool
        ],

        llm=llm,

        verbose=True,

        allow_delegation=False,

        max_iter=max_iter
    )
