import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def main():
    print("Hello from langchain-projects!")
    print(f"{os.environ['GOOGLE_API_KEY']}")

    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

    template = (
        "Tell me about the person {person_name} and another person {another_person}"
    )

    # prompt = PromptTemplate.from_template(template)

    prompt = ChatPromptTemplate.from_template(template=template)

    chain = prompt | llm

    response = chain.invoke(
        {"person_name": "Elon Musk", "another_person": "Narendra Modi"}
    )

    # messages = [
    #     SystemMessage(content="You are a helpful assistant."),
    #     HumanMessage(content="What is Python?"),
    # ]

    # response = llm.invoke(messages)
    print(response.content)


if __name__ == "__main__":
    main()
