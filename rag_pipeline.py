"""
Lightweight RAG Pipeline for HamDard Chatbot
Uses JSON-based storage with simple keyword matching instead of ChromaDB.
This avoids heavy ML dependencies while still providing RAG functionality.
Supports uploading PDFs, text files, and CSV datasets.
"""

import os
import json
import hashlib
import PyPDF2
import pandas as pd

# --- Configuration ---
KB_FILE = "knowledge_base.json"


def load_knowledge_base():
    """Load knowledge base from JSON file."""
    if os.path.exists(KB_FILE):
        try:
            with open(KB_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"documents": []}
    return {"documents": []}


def save_knowledge_base(kb):
    """Save knowledge base to JSON file."""
    try:
        with open(KB_FILE, "w", encoding="utf-8") as f:
            json.dump(kb, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving KB: {e}")


def split_text_into_chunks(text, chunk_size=500):
    """Split text into smaller chunks."""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0

    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1
        if current_length >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# =============================================
# DOCUMENT PROCESSING
# =============================================

def process_pdf(file_obj, source_name="uploaded_pdf"):
    """Extract text from a PDF file."""
    text = ""
    try:
        reader = PyPDF2.PdfReader(file_obj)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""
    return text.strip()


def process_text_file(file_obj, source_name="uploaded_txt"):
    """Extract text from a .txt file."""
    try:
        return file_obj.read().decode("utf-8").strip()
    except Exception as e:
        print(f"Error reading text file: {e}")
        return ""


def process_csv_conversations(file_obj, source_name="uploaded_csv"):
    """Process CSV file with patient-therapist conversations."""
    try:
        df = pd.read_csv(file_obj)
        conversations = []
        columns_lower = [c.lower() for c in df.columns]

        patient_col = None
        therapist_col = None

        for i, col in enumerate(columns_lower):
            if any(word in col for word in ["patient", "user", "client", "input", "question"]):
                patient_col = df.columns[i]
            if any(word in col for word in ["therapist", "assistant", "counselor", "response", "answer", "output"]):
                therapist_col = df.columns[i]

        if patient_col and therapist_col:
            for _, row in df.iterrows():
                conv = f"Patient: {row[patient_col]}\nTherapist: {row[therapist_col]}"
                conversations.append(conv)
        else:
            for _, row in df.iterrows():
                text_parts = [str(val) for val in row.values if pd.notna(val)]
                conversations.append(" ".join(text_parts))

        return conversations
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return []


# =============================================
# KNOWLEDGE BASE MANAGEMENT
# =============================================

def add_document_to_kb(text, source_name):
    """Add a document to the knowledge base."""
    if not text or not text.strip():
        return 0

    kb = load_knowledge_base()
    chunks = split_text_into_chunks(text)

    for chunk in chunks:
        doc_id = hashlib.md5(f"{source_name}:{chunk}".encode()).hexdigest()
        # Avoid duplicates
        if not any(d["id"] == doc_id for d in kb["documents"]):
            kb["documents"].append({
                "id": doc_id,
                "text": chunk,
                "source": source_name,
                "keywords": chunk.lower().split()
            })

    save_knowledge_base(kb)
    return len(chunks)


def add_conversations_to_kb(conversations, source_name):
    """Add patient-therapist conversations to KB."""
    if not conversations:
        return 0

    kb = load_knowledge_base()

    for conv in conversations:
        doc_id = hashlib.md5(f"{source_name}:{conv}".encode()).hexdigest()
        if not any(d["id"] == doc_id for d in kb["documents"]):
            kb["documents"].append({
                "id": doc_id,
                "text": conv,
                "source": source_name,
                "type": "conversation",
                "keywords": conv.lower().split()
            })

    save_knowledge_base(kb)
    return len(conversations)


def query_knowledge_base(query, n_results=3):
    """
    Search knowledge base using keyword matching.
    Returns the most relevant text chunks.
    """
    kb = load_knowledge_base()
    if not kb["documents"]:
        return []

    query_words = set(query.lower().split())

    # Score each document by keyword overlap
    scored_docs = []
    for doc in kb["documents"]:
        doc_words = set(doc.get("keywords", doc["text"].lower().split()))
        overlap = len(query_words & doc_words)
        if overlap > 0:
            scored_docs.append((overlap, doc["text"]))

    # Sort by score descending
    scored_docs.sort(key=lambda x: x[0], reverse=True)

    # Return top n results
    return [text for _, text in scored_docs[:n_results]]


def get_kb_stats():
    """Get knowledge base statistics."""
    kb = load_knowledge_base()
    sources = set()
    for doc in kb["documents"]:
        sources.add(doc.get("source", "unknown"))
    return {
        "total_chunks": len(kb["documents"]),
        "sources": list(sources),
        "num_sources": len(sources)
    }


def clear_knowledge_base():
    """Clear all documents and reload defaults."""
    kb = {"documents": []}
    save_knowledge_base(kb)
    initialize_default_knowledge()
    return True


# =============================================
# DEFAULT KNOWLEDGE BASE
# =============================================

DEFAULT_MENTAL_HEALTH_KNOWLEDGE = [
    """Breathing Exercise - 4-7-8 Technique: This is a calming breathing technique. 
    Breathe in through your nose for 4 seconds. Hold your breath for 7 seconds. 
    Exhale slowly through your mouth for 8 seconds. Repeat 3-4 times. 
    This activates your parasympathetic nervous system and helps reduce anxiety.
    In Roman Urdu: 4 second saans andar lo, 7 second rok ke rakho, 8 second mein 
    dheere se bahar nikalo. Ye technique anxiety aur tension kam karti hai.""",

    """Grounding Technique - 5-4-3-2-1 Method: When feeling anxious or overwhelmed, 
    use your senses to ground yourself. Notice 5 things you can SEE, 4 things you can 
    TOUCH, 3 things you can HEAR, 2 things you can SMELL, 1 thing you can TASTE.
    Roman Urdu: Jab anxiety ho to 5 cheezein dekho, 4 cheezein chuo, 3 awazein suno, 
    2 cheezein sungho, 1 cheez ka taste lo. Ye aapko present moment mein laata hai.""",

    """Journaling for Mental Health: Writing down your thoughts and feelings can help 
    process emotions. Try these prompts: What am I feeling right now and why? 
    What are three things I am grateful for today? What would I tell a friend in my situation?
    Roman Urdu: Apne khayal likhna bohat madad karta hai. Likhein ke aaj aap kya mehsoos 
    kar rahe hain, 3 cheezein jin ka shukr hai, aur apne dost ko kya mashwara dete.""",

    """Progressive Muscle Relaxation: Tense each muscle group for 5 seconds, then release.
    Start from your toes, move to calves, thighs, stomach, hands, arms, shoulders, and face.
    This helps release physical tension caused by stress and anxiety.
    Roman Urdu: Apne muscles ko 5 second ke liye tight karein phir chor dein. 
    Paon se shuru karein aur face tak jayein. Ye tension door karta hai.""",

    """Sleep Hygiene Tips for Students: Maintain a consistent sleep schedule. Avoid screens 
    30 minutes before bed. Keep your room cool and dark. Avoid caffeine after 2 PM.
    Try relaxation techniques before sleeping. Good sleep is essential for mental health.
    Roman Urdu: Neend achi karne ke liye roz ek hi waqt soyen, phone band karein sone se 
    pehle, kamra thanda rakhen, chai dopehr ke baad na piyen.""",

    """When to Seek Professional Help: If you experience persistent sadness lasting more 
    than 2 weeks, inability to function in daily life, thoughts of self-harm or suicide, 
    severe anxiety that interferes with activities, or substance abuse, please seek 
    professional help. In Pakistan, you can contact: Umang Helpline (0311-7786264), 
    Rozan Counseling (0800-22444), or Pakistan Mental Health Helpline (0800-00-009).
    Roman Urdu: Agar 2 hafte se zyada udaasi ho, daily kaam na ho sake, khud ko hurt 
    karne ke khayal ayein, to please professional se madad lein.""",

    """Mindfulness Meditation for Beginners: Sit comfortably. Close your eyes. Focus on 
    your breathing. When your mind wanders, gently bring it back to your breath. Start 
    with 5 minutes daily and gradually increase. Mindfulness reduces stress and improves 
    emotional regulation.
    Roman Urdu: Aram se baithen, aankhein band karein, saans par dhyan den. Jab dimagh 
    bhatkay to wapis saans par layen. 5 minute se shuru karein. Ye stress kam karta hai.""",

    """Understanding Exam Stress: Exam stress is common among students. Symptoms include 
    difficulty sleeping, racing thoughts, difficulty concentrating, and physical symptoms 
    like headaches. Manage it by: creating a study schedule, taking regular breaks, 
    practicing relaxation, eating well, and talking to someone about your worries.
    Roman Urdu: Imtihan ka stress normal hai. Schedule banayein, breaks lein, relax karein, 
    acha khana khayein, aur kisi se apni tension share karein."""
]


def initialize_default_knowledge():
    """Load default mental health knowledge into KB."""
    kb = load_knowledge_base()
    if kb["documents"]:
        return 0

    for i, text in enumerate(DEFAULT_MENTAL_HEALTH_KNOWLEDGE):
        add_document_to_kb(text, f"default_knowledge_{i}")

    return len(DEFAULT_MENTAL_HEALTH_KNOWLEDGE)
