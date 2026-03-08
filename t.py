import fitz  # PyMuPDF
import tiktoken
import requests
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# ---------- CONFIG ----------

INPUT_PDF = "book.pdf"
OUTPUT_PDF = "lean_book.pdf"

OPENROUTER_API_KEY = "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"

MODEL = "anthropic/claude-3-haiku"  # cheap and good for long text

CHUNK_TOKENS = 1500
OVERLAP = 200

USER_PROMPT = """
You are an editor adapting Sherlock Holmes stories for a modern reader who loves deduction, reasoning, and observation.

Your task is to rewrite the given chapter from a Sherlock Holmes story into a leaner but immersive version while preserving the tone and atmosphere of Arthur Conan Doyle.

Follow these rules carefully:

STYLE

- Keep the original Victorian detective atmosphere and Watson’s narrative voice.
- Reduce overly long sentences, repetition, and filler dialogue.
- Keep the prose elegant but clearer and easier to read.
- Maintain the storytelling flow so it still feels like a classic Holmes story.

DEDUCTIONS & OBSERVATIONS

- Preserve and subtly emphasize Holmes’s observations, logical steps, and deductions.
- Keep the reasoning chain intact: observation → inference → deduction.
- Do NOT over-explain Holmes’s thinking.
- Avoid turning deductions into direct explanations or modern analytical commentary.
- Let clues remain slightly mysterious so readers can think along with Holmes.

CONTENT PRESERVATION

- Do not remove clues, evidence, or details that could be important to solving the mystery later.
- Shorten only descriptive padding or repetitive narrative.
- Preserve character dynamics between Sherlock Holmes and Dr. Watson.

STRUCTURE

- Keep the chapter structure and dialogue intact.
- Slightly condense long speeches while preserving meaning.
- Maintain suspense and pacing.

OUTPUT GOAL
The final text should feel like:

- A faithful but streamlined edition of the original Holmes story
- Easier to read
- More focused on reasoning and investigative detail
- Still immersive and atmospheric.

"""

# ---------- TOKENIZER ----------

enc = tiktoken.get_encoding("cl100k_base")

def token_len(text):
    return len(enc.encode(text))


# ---------- PDF EXTRACTION ----------

def extract_text(pdf_path):

    doc = fitz.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text()

    return text


# ---------- CHUNKING ----------

def chunk_text(text, max_tokens=1500, overlap=200):

    tokens = enc.encode(text)
    chunks = []

    start = 0

    while start < len(tokens):

        end = start + max_tokens
        chunk = enc.decode(tokens[start:end])

        chunks.append(chunk)

        start += max_tokens - overlap

    return chunks


# ---------- CHAPTER SPLITTING ----------

def split_into_chapters(chunks):

    chapters = []
    current = []

    for chunk in chunks:

        if "chapter" in chunk.lower() and len(current) > 0:

            chapters.append(current)
            current = []

        current.append(chunk)

    if current:
        chapters.append(current)

    return chapters


# ---------- OPENROUTER CALL ----------

def summarize_chunk(text):

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are an expert book editor."},
            {"role": "user", "content": USER_PROMPT + "\n\n" + text}
        ]
    }

    response = requests.post(url, headers=headers, json=payload)

    data = response.json()

    return data["choices"][0]["message"]["content"]


# ---------- CHAPTER SUMMARIZATION ----------

def summarize_chapters(chapters):

    summarized_chapters = []

    for i, chapter in enumerate(chapters):

        print(f"Processing Chapter {i+1}")

        chapter_summary = ""

        for chunk in chapter:

            summary = summarize_chunk(chunk)

            chapter_summary += summary + "\n\n"

        summarized_chapters.append(chapter_summary)

    return summarized_chapters


# ---------- CREATE PDF ----------

def create_pdf(chapters, output):

    c = canvas.Canvas(output, pagesize=letter)

    width, height = letter
    y = height - 50

    for i, chapter in enumerate(chapters):

        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, y, f"Chapter {i+1}")
        y -= 40

        c.setFont("Helvetica", 11)

        for line in chapter.split("\n"):

            if y < 50:
                c.showPage()
                y = height - 50
                c.setFont("Helvetica", 11)

            c.drawString(50, y, line[:95])
            y -= 14

        c.showPage()
        y = height - 50

    c.save()


# ---------- MAIN ----------

def main():

    print("Extracting PDF text...")
    text = extract_text(INPUT_PDF)

    print("Chunking text...")
    chunks = chunk_text(text, CHUNK_TOKENS, OVERLAP)

    print("Detecting chapters...")
    chapters = split_into_chapters(chunks)

    print("Summarizing chapters...")
    summarized = summarize_chapters(chapters)

    print("Generating new PDF...")
    create_pdf(summarized, OUTPUT_PDF)

    print("Done. Lean book saved.")


if __name__ == "__main__":
    main()