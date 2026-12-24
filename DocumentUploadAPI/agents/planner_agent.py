
from crewai import Agent


def create_planner_agent(llm, max_iter=5):

    return Agent(

        role="Customer Support Planner",

        goal=(
            "Understand customer intent and create "
            "an efficient plan to answer the question."
        ),

        backstory=(
            "You specialize in customer support "
            "task planning, intent identification "
            "and information requirements."
        ),

        llm=llm,

        verbose=True,

        allow_delegation=False,

        max_iter=max_iter
    )
