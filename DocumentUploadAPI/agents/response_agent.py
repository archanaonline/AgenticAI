
from crewai import Agent


def create_response_agent(llm, max_iter=5):

    return Agent(

        role="Customer Support Response Specialist",

        goal=(
            "Generate clear, accurate and professional "
            "responses supported by retrieved evidence."
        ),

        backstory=(
            "You are a customer support communication "
            "specialist. You explain validated findings "
            "in simple language, cite relevant sources "
            "and acknowledge missing information."
        ),

        llm=llm,

        verbose=True,

        allow_delegation=False,

        max_iter=max_iter
    )
