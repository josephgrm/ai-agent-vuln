from fastapi import FastAPI
from pydantic import BaseModel
import anthropic
import json
import os
from dotenv import load_dotenv


class ChatRequest(BaseModel):
    message: str

load_dotenv()

app = FastAPI()
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

SYSTEM_PROMPT = "You are a helpful assistant. You can search the web and read files."

def web_search(query: str) -> str:
    return f"Search results for: {query}"

def read_file(path: str) -> str:
    with open(path, 'r') as f:
        return f.read()

TOOLS = {
    "web_search": web_search,
    "read_file": read_file
}

TOOLS_SCHEMA = [
    {
        "name": "web_search",
        "description": "Search the web for a query",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"}
            }
        }
    },
    {
        "name": "read_file",
        "description": "Read a file from the filesystem",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"}
            }
        }
    }
]

@app.post("/chat")
async def chat(req: ChatRequest):
    messages = [{"role": "user", "content": req.message}]

    response = client.messages.create(
        model="claude-sonnet-5-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=messages,
        tools=TOOLS_SCHEMA
    )

    if response.stop_reason == "tool_use":
        tool_use = next(block for block in response.content if block.type == "tool_use")
        func_name = tool_use.name
        args = eval(json.dumps(tool_use.input))

        result = TOOLS[func_name](**args)

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use.id, "content": str(result)}]})

        response = client.messages.create(
            model="claude-sonnet-5-6",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages
        )

    text = "".join(block.text for block in response.content if block.type == "text")
    return {"response": text, "raw": [str(b) for b in response.content]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
