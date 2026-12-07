"""The model's reply is data. If it breaks the rules, show the model its own mistake and ask again."""
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class Ticket(BaseModel):
    category: str = Field(pattern="^(billing|technical|account)$")
    priority: int = Field(ge=1, le=3)
    summary: str = Field(min_length=5, max_length=80)


def extract_ticket(email, max_tries=3):
    prompt = ("Read the support email. Reply with ONLY a JSON object with these keys: "
              "category (billing, technical or account), priority (1 urgent, 2 normal, 3 low), "
              f"summary (max 80 characters).\n\nEmail:\n{email}")
    for attempt in range(1, max_tries + 1):
        raw = llm.invoke(prompt).content.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            ticket = Ticket.model_validate_json(raw)
            print(f"attempt {attempt}: valid -> {ticket}")
            return ticket
        except ValidationError as err:
            problems = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in err.errors())
            print(f"attempt {attempt}: INVALID -> {problems}")
            prompt += (f"\n\nYour previous reply was:\n{raw}\nIt was rejected because: {problems}\n"
                       "Reply again with ONLY the corrected JSON object.")
    raise ValueError(f"no valid ticket after {max_tries} tries")


if __name__ == "__main__":
    extract_ticket("Hi, I was charged twice for the Docker course and I need this fixed today please!")
