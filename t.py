import fitz  # PyMuPDF
import tiktoken
import requests
import json
import time
import os
import logging
from datetime import datetime
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from tqdm import tqdm
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json

# ---------- CONFIG ----------

# Default configuration
DEFAULT_CONFIG = {
    "input_pdf": "book.pdf",
    "output_pdf": "lean_book.pdf",
    "openrouter_api_key": "",
    "model": "anthropic/claude-3-haiku",
    "chunk_tokens": 1500,
    "overlap": 200,
    "max_retries": 3,
    "retry_delay": 2,
    "max_workers": 3,
    "batch_mode": False,
    "log_level": "INFO"
}

def load_config(config_file="config.json"):
    """Load configuration from JSON file"""
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
        return {**DEFAULT_CONFIG, **config}
    return DEFAULT_CONFIG

def save_config(config, config_file="config.json"):
    """Save configuration to JSON file"""
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)

# Load configuration
config = load_config()

INPUT_PDF = config["input_pdf"]
OUTPUT_PDF = config["output_pdf"]
OPENROUTER_API_KEY = config["openrouter_api_key"] or os.getenv("OPENROUTER_API_KEY", "")
MODEL = config["model"]
CHUNK_TOKENS = config["chunk_tokens"]
OVERLAP = config["overlap"]
MAX_RETRIES = config["max_retries"]
RETRY_DELAY = config["retry_delay"]
MAX_WORKERS = config["max_workers"]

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


# ---------- LOGGING SETUP ----------

def setup_logging(log_level="INFO"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'holmes_editor_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging(config["log_level"])

# ---------- TEXT ANALYSIS ----------

def analyze_text(text):
    """Analyze text statistics"""
    words = len(text.split())
    chars = len(text)
    sentences = len(re.findall(r'[.!?]+', text))
    paragraphs = len([p for p in text.split('\n\n') if p.strip()])
    
    return {
        "words": words,
        "characters": chars,
        "sentences": sentences,
        "paragraphs": paragraphs,
        "avg_words_per_sentence": words / sentences if sentences > 0 else 0,
        "avg_chars_per_word": chars / words if words > 0 else 0
    }

# ---------- OPENROUTER CALL WITH RETRY ----------

def summarize_chunk_with_retry(text, chunk_id=None):
    """Summarize chunk with retry mechanism"""
    
    for attempt in range(MAX_RETRIES):
        try:
            return summarize_chunk(text, chunk_id)
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed for chunk {chunk_id}: {str(e)}")
            if attempt < MAX_RETRIES - 1:
                logger.info(f"Retrying in {RETRY_DELAY} seconds...")
                time.sleep(RETRY_DELAY)
            else:
                logger.error(f"All {MAX_RETRIES} attempts failed for chunk {chunk_id}")
                raise

def summarize_chunk(text, chunk_id=None):
    """Enhanced API call with better error handling"""
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost",
        "X-Title": "Sherlock Holmes Editor"
    }
    
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are an expert book editor specializing in classic literature."},
            {"role": "user", "content": USER_PROMPT + "\n\n" + text}
        ],
        "max_tokens": 1500,
        "temperature": 0.7
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if "choices" in data and len(data["choices"]) > 0:
            content = data["choices"][0]["message"]["content"]
            logger.info(f"Successfully processed chunk {chunk_id}")
            return content
        elif "error" in data:
            error_msg = data["error"].get("message", "Unknown API error")
            logger.error(f"API error for chunk {chunk_id}: {error_msg}")
            raise Exception(f"API Error: {error_msg}")
        else:
            logger.error(f"Unexpected response structure for chunk {chunk_id}: {data}")
            raise Exception("Unexpected API response structure")
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed for chunk {chunk_id}: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error for chunk {chunk_id}: {str(e)}")
        raise


# ---------- ENHANCED CHAPTER SUMMARIZATION ----------

def process_chunk_parallel(args):
    """Process a single chunk for parallel execution"""
    chunk, chunk_id = args
    try:
        summary = summarize_chunk_with_retry(chunk, chunk_id)
        return chunk_id, summary, None
    except Exception as e:
        return chunk_id, None, str(e)

def summarize_chapters_parallel(chapters):
    """Summarize chapters using parallel processing with progress bars"""
    summarized_chapters = []
    total_chunks = sum(len(chapter) for chapter in chapters)
    
    logger.info(f"Processing {len(chapters)} chapters with {total_chunks} total chunks")
    
    # Prepare all chunks with IDs
    all_chunks = []
    chunk_id = 0
    for chapter_idx, chapter in enumerate(chapters):
        for chunk in chapter:
            all_chunks.append((chunk, f"ch{chapter_idx+1}_chunk{chunk_id}"))
            chunk_id += 1
    
    # Process chunks in parallel with progress bar
    results = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_chunk = {executor.submit(process_chunk_parallel, args): args[1] for args in all_chunks}
        
        with tqdm(total=total_chunks, desc="Processing chunks", unit="chunk") as pbar:
            for future in as_completed(future_to_chunk):
                chunk_id_result, summary, error = future.result()
                results[chunk_id_result] = (summary, error)
                pbar.update(1)
    
    # Reassemble chapters from processed chunks
    chunk_id = 0
    for chapter_idx, chapter in enumerate(chapters):
        chapter_summary = ""
        for chunk in chapter:
            chunk_key = f"ch{chapter_idx+1}_chunk{chunk_id}"
            summary, error = results[chunk_key]
            
            if error:
                logger.error(f"Failed to process {chunk_key}: {error}")
                chapter_summary += f"[ERROR: {error}]\n\n"
            else:
                chapter_summary += summary + "\n\n"
            chunk_id += 1
        
        summarized_chapters.append(chapter_summary.strip())
    
    return summarized_chapters

def summarize_chapters(chapters):
    """Fallback sequential processing with progress bar"""
    summarized_chapters = []
    
    with tqdm(total=len(chapters), desc="Processing chapters", unit="chapter") as pbar:
        for i, chapter in enumerate(chapters):
            logger.info(f"Processing Chapter {i+1}")
            
            chapter_summary = ""
            chunk_count = len(chapter)
            
            with tqdm(total=chunk_count, desc=f"Chapter {i+1} chunks", leave=False) as chunk_pbar:
                for chunk in chapter:
                    try:
                        summary = summarize_chunk_with_retry(chunk, f"ch{i+1}")
                        chapter_summary += summary + "\n\n"
                    except Exception as e:
                        logger.error(f"Failed to process chunk in chapter {i+1}: {str(e)}")
                        chapter_summary += f"[ERROR: {str(e)}]\n\n"
                    chunk_pbar.update(1)
            
            summarized_chapters.append(chapter_summary.strip())
            pbar.update(1)
    
    return summarized_chapters


# ---------- ENHANCED PDF CREATION ----------

def create_pdf(chapters, output, include_stats=True):
    """Create PDF with optional statistics page"""
    c = canvas.Canvas(output, pagesize=letter)
    
    # Add statistics page if requested
    if include_stats and chapters:
        c.setFont("Helvetica-Bold", 20)
        c.drawString(50, 750, "Sherlock Holmes Editor - Statistics")
        
        y = 700
        c.setFont("Helvetica", 12)
        
        total_text = "\n\n".join(chapters)
        stats = analyze_text(total_text)
        
        stats_lines = [
            f"Total Chapters: {len(chapters)}",
            f"Total Words: {stats['words']:,}",
            f"Total Characters: {stats['characters']:,}",
            f"Total Sentences: {stats['sentences']:,}",
            f"Total Paragraphs: {stats['paragraphs']:,}",
            f"Avg Words/Sentence: {stats['avg_words_per_sentence']:.1f}",
            f"Processing Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Model Used: {MODEL}"
        ]
        
        for line in stats_lines:
            c.drawString(50, y, line)
            y -= 25
        
        c.showPage()
    
    # Add chapters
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

# ---------- BATCH PROCESSING ----------

def process_single_pdf(input_path, output_path=None):
    """Process a single PDF file"""
    if not output_path:
        base_name = Path(input_path).stem
        output_path = f"{base_name}_lean.pdf"
    
    logger.info(f"Processing {input_path} -> {output_path}")
    
    try:
        print(f"Extracting text from {input_path}...")
        text = extract_text(input_path)
        
        print("Analyzing original text...")
        original_stats = analyze_text(text)
        logger.info(f"Original: {original_stats['words']:,} words, {original_stats['characters']:,} chars")
        
        print("Chunking text...")
        chunks = chunk_text(text, CHUNK_TOKENS, OVERLAP)
        
        print("Detecting chapters...")
        chapters = split_into_chapters(chunks)
        
        print(f"Found {len(chapters)} chapters")
        
        print("Summarizing chapters...")
        if MAX_WORKERS > 1:
            summarized = summarize_chapters_parallel(chapters)
        else:
            summarized = summarize_chapters(chapters)
        
        print("Generating new PDF...")
        create_pdf(summarized, output_path)
        
        # Analyze final text
        final_text = "\n\n".join(summarized)
        final_stats = analyze_text(final_text)
        
        # Print summary
        reduction_pct = ((original_stats['words'] - final_stats['words']) / original_stats['words']) * 100
        
        print(f"\n✅ Processing complete!")
        print(f"📊 Original: {original_stats['words']:,} words")
        print(f"📊 Final: {final_stats['words']:,} words")
        print(f"📉 Reduction: {reduction_pct:.1f}%")
        print(f"💾 Saved to: {output_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to process {input_path}: {str(e)}")
        print(f"❌ Error processing {input_path}: {str(e)}")
        return False

def batch_process_pdfs(input_dir, output_dir=None):
    """Process multiple PDF files in a directory"""
    if not output_dir:
        output_dir = f"{input_dir}_processed"
    
    Path(output_dir).mkdir(exist_ok=True)
    
    pdf_files = list(Path(input_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {input_dir}")
        return
    
    print(f"Found {len(pdf_files)} PDF files to process")
    
    successful = 0
    with tqdm(total=len(pdf_files), desc="Batch processing", unit="file") as pbar:
        for pdf_file in pdf_files:
            output_path = Path(output_dir) / f"{pdf_file.stem}_lean.pdf"
            if process_single_pdf(str(pdf_file), str(output_path)):
                successful += 1
            pbar.update(1)
    
    print(f"\n🎉 Batch processing complete: {successful}/{len(pdf_files)} files processed successfully")

# ---------- COMMAND LINE INTERFACE ----------

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Sherlock Holmes Book Editor")
    parser.add_argument("--input", "-i", help="Input PDF file or directory")
    parser.add_argument("--output", "-o", help="Output PDF file or directory")
    parser.add_argument("--config", "-c", default="config.json", help="Configuration file")
    parser.add_argument("--batch", "-b", action="store_true", help="Batch process directory")
    parser.add_argument("--parallel", "-p", type=int, help="Number of parallel workers")
    parser.add_argument("--create-config", action="store_true", help="Create default config file")
    return parser.parse_args()

# ---------- ENHANCED MAIN ----------

def main():
    args = parse_arguments()
    
    # Handle config creation
    if args.create_config:
        save_config(DEFAULT_CONFIG, args.config)
        print(f"✅ Created configuration file: {args.config}")
        return
    
    # Load configuration
    global config, OPENROUTER_API_KEY, MODEL, CHUNK_TOKENS, OVERLAP, MAX_WORKERS
    config = load_config(args.config)
    
    # Override with command line arguments
    if args.parallel:
        config["max_workers"] = args.parallel
    
    # Update global variables
    OPENROUTER_API_KEY = config["openrouter_api_key"] or os.getenv("OPENROUTER_API_KEY", "")
    MODEL = config["model"]
    CHUNK_TOKENS = config["chunk_tokens"]
    OVERLAP = config["overlap"]
    MAX_WORKERS = config["max_workers"]
    
    # Validate API key
    if not OPENROUTER_API_KEY:
        print("❌ Error: OpenRouter API key not configured!")
        print("Set OPENROUTER_API_KEY environment variable or add it to config.json")
        return
    
    # Determine input source
    input_source = args.input or config["input_pdf"]
    
    if args.batch or config.get("batch_mode", False):
        # Batch processing
        if not os.path.isdir(input_source):
            print(f"❌ Error: {input_source} is not a directory")
            return
        
        output_dir = args.output or config.get("output_dir", f"{input_source}_processed")
        batch_process_pdfs(input_source, output_dir)
    else:
        # Single file processing
        if not os.path.isfile(input_source):
            print(f"❌ Error: {input_source} not found")
            return
        
        output_file = args.output or config["output_pdf"]
        process_single_pdf(input_source, output_file)


if __name__ == "__main__":
    main()