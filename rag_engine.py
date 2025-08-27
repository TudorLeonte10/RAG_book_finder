import json
import os
import openai
import chromadb
from chromadb.config import Settings
from typing import List
from dotenv import load_dotenv
from tools import is_inapropriate, translate_to_english

load_dotenv()

def get_embedding(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    response = openai.embeddings.create(model=model, input=texts)
    return [d.embedding for d in response.data]

class RAGEngine:
    def __init__(self, summary_path: str, persist_dir: str = "./chroma_db"):
        self.summary_path = summary_path
        with open(summary_path, "r", encoding="utf-8") as f:
            self.book_summaries = json.load(f)

        self.client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))

        # Ștergem colecția veche și reindexăm
        if "book_summaries" in [c.name for c in self.client.list_collections()]:
            self.client.delete_collection("book_summaries")

        self.collection = self.client.create_collection("book_summaries")
        self._reindex()

    def _reindex(self):
        docs, ids = [], []
        for book in self.book_summaries:
            themes = book["themes"]
            full_text = (
                f"{book['summary']}. "
                f"Themes: {themes}. "
                f"Keywords: {themes}."
            )
            print(f"Indexare: {book['title']} → {full_text}")
            docs.append(full_text)
            ids.append(book["title"])
        embeddings = get_embedding(docs)
        self.collection.add(documents=docs, ids=ids, embeddings=embeddings)
        print("Reindexare completă!")

    def gpt_select_best_match(self, query: str, candidate_titles: list) -> str | None:
        translated_query = translate_to_english(query)

        prompt = (
            f"Cerință: {translated_query}\n"
            f"Titluri disponibile:\n" +
            "\n".join(f"- {title}" for title in candidate_titles) +
            "\n\n"
            "Care titlu este cel mai potrivit pentru cerință? "
            "Dacă niciunul nu se potrivește, răspunde exact cu 'None'."
        )

        try:
            res = openai.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "Ești un asistent care selectează titlul de carte cel mai potrivit."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0
            )
            reply = res.choices[0].message.content.strip()
            return None if reply.lower() == "none" else reply

        except Exception as e:
            print(f"Eroare GPT selector: {e}")
            return None

    def search(self, query: str) -> str | None:
        translated_query = translate_to_english(query)
        print("🔁 Tradus:", translated_query)
        
        if is_inapropriate(query):
            print("Limbaj inadecvat detectat.")
            return None

        query_embedding = get_embedding([translated_query])[0]
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )

        candidate_titles = [title for group in result["ids"] for title in group if title]
        print(f"Candidați: {candidate_titles}")

        selected = self.gpt_select_best_match(query, candidate_titles)
        if selected is None:
            print("Nicio carte potrivită (decizie GPT).")
        return selected
