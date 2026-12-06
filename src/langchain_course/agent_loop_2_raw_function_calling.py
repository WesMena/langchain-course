from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
import ollama

MAX_ITERATIONS = 10
MODEL = "qwen3.5:0.8b"

#without langchain, we need to manually trace LLM calls for langsmith
@traceable(name="llm chat", run_type="llm")
def ollama_chat_traced(messages):
    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)



@traceable(run_type=tool)
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""
    print(f" >> Executing get product price for product {product}")
    prices = {"laptop": 699.99, "headphones": 149.49, "keyboard": 117.20}

    return prices.get(product, 0)


@traceable(run_type=tool)
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount based on the user's tier and return the final price"""
    print(
        f" >> Executing apply discount for with price {price} and tier {discount_tier}"
    )
    discount_percentages = {"bronze": 5, "silver": 10, "gold": 15}

    discount = discount_percentages.get(discount_tier, 0)

    return round(price * (1 - discount / 100), 2)


@traceable(name="ReAct Agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount
    }
    llm = init_chat_model(f"ollama:{MODEL}")
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        {
            "role": "system",
            "content":(
                "You are a helpful shopping assistant with acccess to a product catalog tool and a discount tool"
                "STRICT RULES, follow these exactly:"
                "1. NEVER guess or assume any product price. You must call the get_product_price tool to get the real price"
                "2. Only call apply_discount after you've received a price from get_product_price. Pass the exact price along with a provided discount tier, if applicable"
                "3. NEVER calculate discounts yourself, rely on the apply_discount tool"
                "4. Do not assume a user's discount tier if not provided"
            )
        },
        {"role": "user", "content": question}
    ]

    # Basic manual implementation of the ReAct loop
    for iteration in range(1, MAX_ITERATIONS + 1):
      
        res = ollama_chat_traced(messages=messages)
        ai_message = res.message
        tool_calls = ai_message.tool_calls

        # if there are no tool calls, that's the final answer
        if not tool_calls:
            response = ai_message.content[-1].get("text")
            print(f"\nFinal Answer: {response}")
            return response

        # process only the first tool call(for demo purposes of understanding the ReAct loop)
        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments
        print(f"tool selected {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found")

        observation = tool_to_use(**tool_args)

        print(f"tool result {observation}")

        # accumulate memory in every turn, so it doesn't become stuck doing the same over and over
        messages.append(ai_message)

        messages.append({
            "role": "tool",
            "content": str(observation)
        })
    print("Err: max iterations reached without an answer")
    return None


tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog",
            "parameters": {
                "product": {
                    "type": "string",
                    "description": "The product name, example 'headphones', 'keyboard', or 'laptop'",
                }
            },
            "required": ["product"],
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Look up the price of a product in the catalog",
            "parameters": {
                "price": {"type": "number", "description": "The original price"},
                "discount_tier": {
                    "type": "string",
                    "description": "The discount tier: 'bronze', 'silver', or 'gold",
                },
            },
            "required": ["price", "discount_tier"],
        },
    },
]

def main() -> None:
    print("test")
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    print(result)


if __name__ == "__main__":
    main()
