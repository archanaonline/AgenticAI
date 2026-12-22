from fastapi import FastAPI

app = FastAPI(
    title="Agentic AI Customer Support",
    version="1.0.0"
)

@app.get("/")
def home():
    return {"message": "Agentic AI API is running"}


class Agent:

    

    def __init__(self, llm, tools, memory):
        self.llm = llm
        self.tools = tools
        self.memory = memory

    def run(self, user_input):

        context = self.memory.get_context()

        response = self.llm.generate(
            user_input,
            context
        )

        return response
