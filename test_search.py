from rag_engine import RAGEngine
from tools import get_summary_by_title, get_themes_by_title

def test_query(query: str):
    print(f"🔍 Query original: {query}")
    rag = RAGEngine("book_summaries.json")
    title = rag.search(query)

    if not title:
        print("❌ GPT a decis că nu există o carte potrivită pentru cererea ta.")
        return

    summary = get_summary_by_title(title)
    themes = get_themes_by_title(title)

    print(f"✅ Carte aleasă: {title}")
    print(f"📘 Rezumat: {summary}")
    print(f"🎯 Teme: {themes}")

if __name__ == "__main__":
    test_query("O carte cu magie și aventură")
    test_query("Ceva despre iubire și iluzii")
    test_query("Ceva cu calculatoare cuantice și nave spațiale")  
