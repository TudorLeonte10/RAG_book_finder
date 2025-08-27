import os
import json
import openai
from dotenv import load_dotenv
from rag_engine import RAGEngine
from tools import generate_image, get_summary_by_title, get_themes_by_title
from tools import is_inapropriate, translate_from_english

load_dotenv()

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_summary_by_title",
            "description": "Returnează rezumatul complet pentru o carte dată.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Titlul exact al cărții"
                    }
                },
                "required": ["title"]
            }
        }
    }
]

rag_instance = None
def get_rag_instance():
    global rag_instance
    if rag_instance is None:
        rag_instance = RAGEngine("book_summaries.json")
    return rag_instance

rag = get_rag_instance()

def ask_chatbot(user_input: str) -> str:
    if is_inapropriate(user_input):
        return "Te rog să folosești un limbaj respectuos. Sunt aici să te ajut cu recomandări de cărți. "

    title = rag.search(user_input)
    if not title:
        return "Nu am găsit nicio carte potrivită pentru cererea ta."

    messages = [
        {"role": "system", "content": "Ești un asistent prietenos care recomandă cărți într-un mod natural și cald."},
        {"role": "user", "content": f"Ce ai recomanda cu tema '{user_input}'? Cartea găsită este '{title}'. Oferă o introducere scurtă și spune că voi primi și un rezumat complet după aceea."}
    ]

    try:
        res = openai.chat.completions.create(
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o"),
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        choice = res.choices[0]

        if choice.finish_reason == "tool_calls":
            tool_call = choice.message.tool_calls[0]
            args = json.loads(tool_call.function.arguments)

            if tool_call.function.name == "get_summary_by_title":
                summary = get_summary_by_title(args["title"])
                return (
                    f"{choice.message.content.strip()}\n\n"
                    f"📘 **Rezumat predefinit pentru '{args['title']}':**\n{translate_from_english(summary)}"
                )


        image_prompt = f"An artistic illustration inspired by the book '{title}' with themes like {get_themes_by_title(title)}"
        image_url = generate_image(image_prompt)

        raw_response = choice.message.content.strip()
        return translate_from_english(raw_response), f"![Imagine carte]({image_url})"

    except Exception as e:
        print("Eroare GPT:", e)
        summary = get_summary_by_title(title)
        return f"Îți recomand cartea **{title}**. Iată un scurt rezumat:\n\n{summary}"
