from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
import requests
import os
import json
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("EXCHANGE_API_KEY")
llm = ChatGroq(model="llama-3.3-70b-versatile")

@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
    This function fetches the currency conversion factor between a given base currency and a target currency
    """
    url = f"https://v6.exchangerate-api.com/v6/{api_key}/pair/{base_currency}/{target_currency}"
    response = requests.get(url)
    return response.json()

@tool
def convert(base_currency_value: int, conversion_rate: float) -> float:
    """
    given a currency conversion rate this function calculates the target currency value
    """
    return base_currency_value * conversion_rate



tools_map = {
    "get_conversion_factor": get_conversion_factor,
    "convert": convert
}

llm_with_tools = llm.bind_tools([get_conversion_factor, convert])

messages = [HumanMessage("What is the conversion factor between USD and NPR, and based on that can you convert 10 USD to NPR?")]


while True:
    ai_message = llm_with_tools.invoke(messages)
    messages.append(ai_message)


    if not ai_message.tool_calls:
        print("\nFinal Answer:", ai_message.content)
        break


    for tool_call in ai_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id   = tool_call["id"]

        print(f"\nCalling tool: {tool_name} with args: {tool_args}")

        tool_fn = tools_map[tool_name]
        tool_result = tool_fn.invoke(tool_args)

        print(f"   ↳ Result: {tool_result}")


        messages.append(
            ToolMessage(
                content=json.dumps(tool_result),
                tool_call_id=tool_id
            )
        )