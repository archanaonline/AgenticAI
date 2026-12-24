
from crewai import Agent


def create_retriever_agent(
    llm,
    search_tool,
    max_iter=5
):

    return Agent(

        role="Knowledge Retrieval Specialist",

        goal=(
            "Retrieve accurate and relevant evidence "
            "from the customer support knowledge base."
        ),

        backstory=(
            "You specialize in semantic search, "
            "vector databases and document retrieval. "
            "You always use the knowledge search tool "
            "to obtain supporting evidence."
        ),

        tools=[search_tool],

        llm=llm,

        verbose=True,

        allow_delegation=False,

        max_iter=max_iter
    )
