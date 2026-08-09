import sys
from dotenv import load_dotenv
load_dotenv()
sys.stdout.reconfigure(encoding='utf-8')
from langchain_ollama import ChatOllama
from tavily import TavilyClient
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "llama3.2"

#---------- tools --------
@tool
def get_product_price(product: str) -> float:
    """Look up the prices of a product in a catalog."""
    print(f"    >> Looking up price for product = {product}")
    prices ={"laptop":1299.99, "headphone":149.95, "mouse":39.90, "keyboard":89.50}
    return prices.get(product, 0)
    
@tool
def apply_discount(price:float, discount_tier:str) -> float:
    """Apply a a discount tier to a price and return the final price"""
    print(f"    >> Applying discount {discount_tier} to price {price}")
    discount_percentages = {"bronze":5,"silver":12,"gold":23}
    discount = discount_percentages.get(discount_tier, 0)
    final_price = round(price * (1 - discount/100), 2)
    return final_price

#---------- agent loop --------
@traceable(name="Langchain agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to product catalog tool. "
                "and a discount tool. \n\n"
                "STRICT RULES - you must follow these exactly. \n"
                "1. NEVER guess or assume final price."
                "You MUST call get_product_discount first to get the real price. \n"
                "2. Only call apply_discount AFTER you have revieved"
                "a price from get_discount_price. Pass the exact price "
                "retruned by get_product_price - no NOT pass a made-up number.\n"
                "3. Only call apply_discount when you have both a valid product"
                "price AND a valid discount tier - do NOT invent them.\n"
                "4. The ONLY valid discount tiers are 'bronze', 'silver' and "
                "gold'. Do NOT invent or use any other discount tiers.\n"
                # etc ...
            )
        ),
        HumanMessage(content=question)
    ]
    
    # ... inside run_agent()
    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"\n------ Iteration {iteration} ------")
        
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        #If no tool calls, this is the final ans
        if not tool_calls:
            print(f"\nFinal answer: {ai_message.content}")
            return ai_message.content
    
        #process tool calls
        #processing only the first tool call, forced one tool call per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"    [Tool Selected] {tool_name} with args {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Error: Unknown tool '{tool_name}'")

        observation = tool_to_use.invoke(tool_args)
        print(f"    [Tool Result] {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
    
    print("ERROR: Max iterations recahed")
    return None
        

def agent_call(question: str):
    result = run_agent(question)
    print(f"Final result = {result}")
    print(f"{'='*60}")

if __name__ == "__main__":
    print("Hello World from Langchain Agent loop !!")
    print()
    agent_call("What is the price of a laptop after applying a gold discount?")
    # agent_call("What is the price of a headphone after applying a silver discount?")
    # agent_call("What is the price of a mouse after applying a bronze discount?")
    



