"""
Prompt Engineering Project
UNCC - Design and Development of Generative AI Applications

Name: Azar Salaam
"""

import os

from dotenv import load_dotenv
from groq import Groq


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


class GroqClient:
    """Wrapper class for Groq API interactions."""

    def __init__(self, api_key):
        """Initialize the Groq client."""
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY was not found. Add it to a .env file in this project folder."
            )

        self.client = Groq(api_key=api_key)

    def call_llm(
        self,
        model_name,
        messages,
        reasoning_effort=None,
        reasoning_format=None,
        include_reasoning=None,
    ):
        """Query the Groq API and return the model's text response."""
        try:
            if reasoning_format is not None and include_reasoning is not None:
                raise ValueError(
                    "Use reasoning_format or include_reasoning, not both in the same request."
                )

            kwargs = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.3,
                "max_completion_tokens": 2048,
            }

            if reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort

            if reasoning_format is not None:
                kwargs["reasoning_format"] = reasoning_format

            if include_reasoning is not None:
                kwargs["include_reasoning"] = include_reasoning

            completion = self.client.chat.completions.create(**kwargs)
            message = completion.choices[0].message

            if not message.content:
                return "The model returned an empty response."

            return message.content

        except Exception as e:
            return f"Error querying the LLM: {e}"


class PythonHelpBot:
    """Command-line chatbot that compares four LLM responses."""

    MODEL_A = "openai/gpt-oss-20b"
    MODEL_B = "openai/gpt-oss-120b"
    MODEL_C = "qwen/qwen3.6-27b"
    MODEL_D = "qwen/qwen3.8-27b"
    EVALUATOR_MODEL = "openai/gpt-oss-safeguard-20b"

    REASONING_EFFORT = "medium"
    REASONING_FORMAT = "hidden"
    INCLUDE_REASONING = False

    PROMPT_TECHNIQUES = {
        "1": "Zero-Shot",
        "2": "Few-Shot",
        "3": "Chain-of-Thought",
    }

    def __init__(self, groq_client):
        """Initialize the chatbot."""
        self.groq_client = groq_client

        self.system_prompt = """
You are a Python Help Assistant. Answer questions about Python 3.13 accurately
and clearly. Prefer runnable examples and Python best practices. When debugging,
identify the cause of the problem before presenting the correction. Do not invent
libraries, functions, or language features. Keep explanations focused enough for
a student to follow and test.
""".strip()

        self.prompts = {
            "Zero-Shot": """
Answer the following Python programming question directly.

Requirements:
- Give a clear explanation.
- Provide runnable Python code when code is useful.
- Follow Python best practices.
- Mention an important edge case or common mistake when relevant.

Python question:
{user_query}
""",
            "Few-Shot": """
Answer the final Python question by following the style demonstrated in these
examples.

Example 1
Question: How do I loop through a list and print each value?
Answer:
Use a for loop because Python iterates directly over list elements.

for value in values:
    print(value)

Avoid looping over indexes unless the index itself is needed.

Example 2
Question: Why does my function return None?
Answer:
A Python function returns None when execution reaches the end without a return
statement. Add a return statement for the value the caller should receive.

def square(number):
    return number * number

Now answer the new question with the same pattern: explain the cause or concept,
give a small runnable example, and mention a useful best-practice note.

Question:
{user_query}
""",
            "Chain-of-Thought": """
Analyze the following Python problem carefully before answering. Work through
the logic step by step, check the proposed solution for syntax and correctness,
and consider relevant edge cases. Then present a concise final response containing:

1. The main idea or cause.
2. A correct runnable Python example when appropriate.
3. A brief explanation of why the solution works.
4. One relevant best-practice or pitfall.

Python question:
{user_query}
""",
        }

    def display_welcome(self):
        """Display welcome message."""
        print("\nWelcome to the Python Help Assistant!")
        print("\nThis chatbot will compare responses from four different models:")
        print(f"  Model A: {self.MODEL_A}")
        print(f"  Model B: {self.MODEL_B}")
        print(f"  Model C: {self.MODEL_C}")
        print(f"  Model D: {self.MODEL_D}")
        print(
            f"  Evaluator Model: {self.EVALUATOR_MODEL} "
            "(will judge the four answers)"
        )

    def display_prompt_techniques(self):
        """Display available prompting techniques."""
        print("\nChoose a prompting technique:")
        for key, technique in self.PROMPT_TECHNIQUES.items():
            print(f"{key}. {technique}")
        print("4. Exit")

    def get_user_input(self, prompt):
        """Get and clean console input."""
        return input(prompt).strip()

    def select_prompt_technique(self):
        """Handle prompt-technique selection."""
        self.display_prompt_techniques()
        choice = self.get_user_input("Enter your choice (1, 2, 3, or 4 to exit): ")

        if choice == "4":
            return "exit"

        if choice in self.PROMPT_TECHNIQUES:
            return self.PROMPT_TECHNIQUES[choice]

        print("Invalid choice! Please select 1, 2, 3, or 4.")
        return None

    def get_user_query(self):
        """Get the user's Python question."""
        print("\n" + "=" * 60)
        print("Please enter your Python programming question.")
        print("Example: Why does my list index cause an IndexError?")
        print("=" * 60)

        user_query = self.get_user_input("\nYour query: ")

        if not user_query:
            user_query = "How do I print hello world?"

        return user_query

    def reasoning_settings_for(self, model_name):
        """Return reasoning arguments supported by the selected model."""
        if model_name in {
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
        }:
            return {
                "reasoning_effort": self.REASONING_EFFORT,
                "include_reasoning": self.INCLUDE_REASONING,
            }

        if model_name == "qwen/qwen3.6-27b":
            return {
                "reasoning_effort": "default",
                "reasoning_format": self.REASONING_FORMAT,
            }

        if model_name == "qwen/qwen3.8-27b":
            return {
                "reasoning_effort": self.REASONING_EFFORT,
                "reasoning_format": self.REASONING_FORMAT,
            }

        return {}

    def query_model(self, model_name, prompt_type, user_query):
        """Query one model using the selected prompting technique."""
        user_message = self.prompts[prompt_type].format(
            user_query=user_query
        ).strip()

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]

        reasoning_kwargs = self.reasoning_settings_for(model_name)

        return self.groq_client.call_llm(
            model_name,
            messages,
            **reasoning_kwargs,
        )

    def evaluate_responses(
        self,
        user_query,
        response_a,
        response_b,
        response_c,
        response_d,
    ):
        """Use the evaluator model to select the strongest response."""
        evaluation_prompt = f"""
You are evaluating four candidate answers to the same Python programming
question.

Original Python question:
{user_query}

Evaluation criteria:
1. Correctness: Is the Python explanation and code technically correct?
2. Clarity: Is the answer understandable and appropriately organized?
3. Best practices: Does it recommend idiomatic, safe, maintainable Python?
4. Relevance: Does it directly answer the user's actual question?
5. Usefulness: Could a student reasonably apply or run the answer?

If a response contains an API error instead of an answer, treat that as a major
failure.

Response A:
{response_a}

Response B:
{response_b}

Response C:
{response_c}

Response D:
{response_d}

Choose exactly one winner.

Return your judgment in this format:

Which response is better: <A/B/C/D>
Brief explanation of why: <short explanation>
Key strengths of the winning response: <short strengths>
""".strip()

        evaluator_policy = """
# Python Answer Evaluation Policy

## Instructions
Compare the four candidate answers to the original Python question and choose
exactly one winner. Apply the criteria consistently and do not favor a response
because of its label or length.

## Criteria
- Correctness of Python explanations and code
- Clarity and organization
- Python best practices
- Relevance to the original question
- Practical usefulness to a student

## Required decision
Return one winner: A, B, C, or D, followed by a brief explanation and the key
strengths of the winning response.
""".strip()

        messages = [
            {"role": "system", "content": evaluator_policy},
            {"role": "user", "content": evaluation_prompt},
        ]

        return self.groq_client.call_llm(
            self.EVALUATOR_MODEL,
            messages,
            reasoning_effort="medium",
            include_reasoning=False,
        )

    def run_one_round(self, prompt_type):
        """Ask one question, query all four models, and evaluate them."""
        user_query = self.get_user_query()

        print(f"\nPrompting technique: {prompt_type}")
        print("\nQuerying all models...\n")

        print("=" * 80)
        print(f"MODEL A ({self.MODEL_A}):")
        print("=" * 80)
        response_a = self.query_model(self.MODEL_A, prompt_type, user_query)
        print(response_a)

        print("\n" + "=" * 80)
        print(f"MODEL B ({self.MODEL_B}):")
        print("=" * 80)
        response_b = self.query_model(self.MODEL_B, prompt_type, user_query)
        print(response_b)

        print("\n" + "=" * 80)
        print(f"MODEL C ({self.MODEL_C}):")
        print("=" * 80)
        response_c = self.query_model(self.MODEL_C, prompt_type, user_query)
        print(response_c)

        print("\n" + "=" * 80)
        print(f"MODEL D ({self.MODEL_D}):")
        print("=" * 80)
        response_d = self.query_model(self.MODEL_D, prompt_type, user_query)
        print(response_d)

        print("\n" + "=" * 80)
        print(f"EVALUATION ({self.EVALUATOR_MODEL})")
        print("=" * 80)

        evaluation = self.evaluate_responses(
            user_query,
            response_a,
            response_b,
            response_c,
            response_d,
        )

        print(evaluation)
        print("=" * 80)

    def display_post_evaluation_menu(self):
        """Display the menu shown after an evaluation."""
        print("\nWhat would you like to do next?")
        print("1. Continue conversation with the same prompting technique")
        print("2. Start a new conversation with a different prompting technique")
        print("3. Exit")

    def run(self):
        """Main chatbot execution loop."""
        self.display_welcome()

        prompt_type = None
        while prompt_type is None:
            prompt_type = self.select_prompt_technique()

        if prompt_type == "exit":
            print("\nGoodbye!\n")
            return

        while True:
            self.run_one_round(prompt_type)

            while True:
                self.display_post_evaluation_menu()
                choice = self.get_user_input("Enter your choice (1, 2, or 3): ")

                if choice == "1":
                    break

                if choice == "2":
                    new_prompt_type = None
                    while new_prompt_type is None:
                        new_prompt_type = self.select_prompt_technique()

                    if new_prompt_type == "exit":
                        print("\nGoodbye!\n")
                        return

                    prompt_type = new_prompt_type
                    break

                if choice == "3":
                    print("\nGoodbye!\n")
                    return

                print("Invalid choice! Please select 1, 2, or 3.")


if __name__ == "__main__":
    groq_client = GroqClient(GROQ_API_KEY)
    chatbot = PythonHelpBot(groq_client)
    chatbot.run()
