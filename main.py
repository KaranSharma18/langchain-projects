from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langsmith import traceable

load_dotenv()


@tool
def get_product_price(product: str) -> float:
    """Get the price of the given product

    Args:
        product (str): The product for which price needs to be find out.

    Returns:
        float: the price of the given input product.
    """
    product_prices = {"laptop": 15000, "Television": 10000, "Mobile": 5000}
    return product_prices.get(product, 0)


@tool
def apply_discount_per_tier(price: float, tier: str) -> float:
    """Applied discount on the price as per the given tier and returs the final price after the discount applied

    Args:
        price (float): price of the product without discount
        tier (str): tier of the product to calculate the amount of discount

    Returns:
        float: final price after the discount is applied as per the tier
    """
    discount_per_tier = {"silver": 10, "gold": 15, "platinum": 20}
    discount = discount_per_tier.get(tier, 0)
    return round(price * (1 - (discount / 100)), 2)


@traceable(name="ecommeragent")
def run_agent(question: str):
    max_iterations = 10

    tools = [get_product_price, apply_discount_per_tier]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(model="gemini-2.5-flash", model_provider="google_genai")
    messages = [
        SystemMessage(
            content=(
                "You are a helpful e-commerce shopping assistant. "
                "You have access to two tools: a product catalog tool and a discount tool.\n\n"
                "Available products: laptop, Television, Mobile.\n"
                "Available discount tiers: silver (10%), gold (15%), platinum (20%).\n\n"
                "STRICT RULES — follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "Always call get_product_price first to get the real price.\n"
                "2. Only call apply_discount_per_tier AFTER you have received "
                "a price from get_product_price. Pass the exact price returned — "
                "do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself. Always use apply_discount_per_tier.\n"
                "4. If the user does not mention a discount tier, ask them which tier "
                "to use (silver, gold, or platinum) — do NOT assume one.\n"
                "5. If the product is not in the catalog, inform the user that "
                "the product is not available.\n"
                "6. Always respond with the original price, discount percentage, "
                "and final price in your answer."
            )
        ),
        HumanMessage(content=question),
    ]

    llm_with_tools = llm.bind_tools(tools)

    for itr in range(1, max_iterations + 1):
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls
        if not tool_calls:
            print("Final answer: ", ai_message.content)
            return ai_message.content
        
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        tool_call_id = tool_call.get("id")

        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError("Toolname is absent")
        
        observation = tool_to_use.invoke(tool_args)
        print(f"Tool result: {observation}")

        messages.append(ai_message)

        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    return None


if __name__ == "__main__":
    result = run_agent("What is the price of a laptop in a gold tier discount?")
    print(result)
