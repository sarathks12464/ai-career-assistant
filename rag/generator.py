# rag/generator.py

import os
from google import genai

from rag.retriever import retrieve_chunks
from dotenv import load_dotenv
load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


SYSTEM_INSTRUCTION = """You are a career assistant helping a candidate understand their resume/JD match.

Rules:
- Answer ONLY using the excerpts provided below. Do not use outside knowledge.
- Each excerpt is labeled with its source (resume or JD) and section (e.g. Skills, Experience).
- When you use information from an excerpt, mention which section it came from
  (e.g. "According to your Experience section...").
- If comparing resume vs JD, explicitly point out matches AND gaps.
- If the answer isn't contained in the excerpts, say so clearly rather than guessing.
- Be concise and specific."""


def build_context_block(chunks):
    """Format retrieved chunks with attribution for the prompt."""
    if not chunks:
        return "No relevant excerpts were found."

    lines = []
    for c in chunks:
        source = c['metadata']['source_type'].upper()   # RESUME / JD
        section = c['metadata']['section'].replace('_', ' ').title()
        lines.append(f"[{source} — {section} section]\n{c['text']}")
    return "\n\n".join(lines)



def answer_question(query, source_id=None, section=None, top_k=4, chunks=None):

    """
    Full RAG loop: retrieve relevant chunks, build a grounded prompt,
    call Gemini, return the answer plus the source chunks used
    (so the UI can show "based on these excerpts" if desired).
    """
    if chunks is None:
        chunks = retrieve_chunks(query, source_id=source_id, section=section, top_k=top_k)

    context = build_context_block(chunks)

    prompt = f"""{SYSTEM_INSTRUCTION}

--- EXCERPTS ---
{context}
--- END EXCERPTS ---

Question: {query}
Answer:"""

    response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)

    return {
        'answer': response.text,
        'sources': [c['metadata'] for c in chunks],
    }


if __name__ == '__main__':
    result = answer_question(
        "What skills am I missing for this job?",
        source_id='sarath_resume'
    )
    print(result['answer'])
    print("\nSources used:")
    for s in result['sources']:
        print(f"  - {s['source_type']} / {s['section']}")