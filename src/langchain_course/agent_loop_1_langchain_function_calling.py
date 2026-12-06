from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "gemini-3.5-flash-lite"


@tool
def get_product_price(product: str) -> float:
    """ Look up the price of a product in the catalog """
    print(f" >> Executing get product price for product {product}")
    prices = {
        "laptop": 699.99,
        "headphones": 149.49,
        "keyboard": 117.20
    }

    return prices.get(product, 0);  

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """ Apply a discount based on the user's tier and return the final price """
    print(f" >> Executing apply discount for with price {price} and tier {discount_tier}")
    discount_percentages = {
        "bronze": 5,
        "silver": 10,
        "gold": 15
    }

    discount = discount_percentages.get(discount_tier, 0)

    return round(price * (1 - discount / 100), 2)

@traceable(name = "ReAct Agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    llm = init_chat_model(MODEL, model_provider="google_genai")
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content = (
                 "You are a helpful shopping assistant with acccess to a product catalog tool and a discount tool"
                 "STRICT RULES, follow these exactly:"
                 "1. NEVER guess or assume any product price. You must call the get_product_price tool to get the real price"
                 "2. Only call apply_discount after you've received a price from get_product_price. Pass the exact price along with a provided discount tier, if applicable"
                 "3. NEVER calculate discounts yourself, rely on the apply_discount tool"
                 "4. Do not assume a user's discount tier if not provided"
                                                   
            )
        ),
        HumanMessage (content=question)
    ]

    #Basic manual implementation of the ReAct loop
    for iteration in range(1, MAX_ITERATIONS + 1):
        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        #if there are no tool calls, that's the final answer
        if not tool_calls:
            response = ai_message.content[-1].get('text')
            print(f"\nFinal Answer: {response}")
            return response

        #process only the first tool call(for demo purposes of understanding the ReAct loop)
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        tool_call_id = tool_call.get("id")
        print(f"tool selected {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found")

        observation = tool_to_use.invoke(tool_args)

        print(f"tool result {observation}")

        #accumulate memory in every turn, so it doesn't become stuck doing the same over and over
        messages.append(ai_message)

        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
    print("Err: max iterations reached without an answer")
    return None    

def main() -> None:
    print("test")
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    print(result)


if __name__ == "__main__":
    main()
