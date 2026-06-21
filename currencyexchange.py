from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
import requests  
import os
from dotenv import load_dotenv

load_dotenv()
api_key=os.getenv("EXCHANGE_API_KEY")
@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
    This function fetches the currency conversion factor between a given base currency and a target currency
    """
    url = f"https://v6.exchangerate-api.com/v6/{api_key}/pair/{base_currency}/{target_currency}"
    response = requests.get(url)
    return response.json()

get_conversion_factor.invoke({"base_currency": "USD", "target_currency": "NPR"})  