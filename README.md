# HomeMatch - Personalized Real Estate Listings

A personalized real estate application built for **Future Homes Realty** that leverages Large Language Models (LLMs) and vector databases to transform standard real estate listings into personalized narratives tailored to individual buyer preferences.

## Features

- **Synthetic Listing Generation** — Uses an LLM to generate 10+ diverse, realistic real estate listings
- **Vector Database Storage** — Stores listing embeddings in ChromaDB for semantic search
- **Buyer Preference Matching** — Collects structured buyer preferences and performs semantic search to find the best matches
- **Personalized Descriptions** — Rewrites listing descriptions to emphasize features relevant to the buyer, without altering factual information

## Prerequisites

- Python 3.9+
- A Vocareum OpenAI API key

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/dlee-mindcurv/generative-ai-personalized-real-estate-agent.git
   cd generative-ai-personalized-real-estate-agent
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set your API key in `HomeMatch.py` and/or `HomeMatch.ipynb`:
   ```python
   os.environ["OPENAI_API_KEY"] = "your-api-key-here"
   ```

## Usage

### Python Script
```bash
python HomeMatch.py
```

### Jupyter Notebook
```bash
jupyter notebook HomeMatch.ipynb
```

Run all cells sequentially. The notebook includes markdown explanations for each step.

## Project Structure

| File | Description |
|------|-------------|
| `HomeMatch.py` | Standalone Python application |
| `HomeMatch.ipynb` | Jupyter Notebook with step-by-step walkthrough |
| `listings` | Generated real estate listings (created at runtime) |
| `requirements.txt` | Python dependencies |
| `INSTRUCTIONS.md` | Project instructions and rubric guidance |

## How It Works

1. **Generate Listings** — The LLM produces structured JSON listings with neighborhood, price, bedrooms, bathrooms, size, description, and neighborhood description
2. **Build Vector Store** — Listings are embedded using `all-MiniLM-L6-v2` (HuggingFace) and stored in ChromaDB
3. **Define Preferences** — Buyer answers 5 preference questions covering size, priorities, amenities, transportation, and urbanity
4. **Semantic Search** — Buyer preferences are embedded and matched against listings via cosine similarity
5. **Personalize** — The LLM rewrites matched listing descriptions to highlight buyer-relevant features while preserving all factual details

## Tech Stack

- **LLM**: OpenAI GPT-3.5 Turbo Instruct (via Vocareum proxy)
- **Embeddings**: HuggingFace `all-MiniLM-L6-v2`
- **Vector DB**: ChromaDB 0.4.12
- **Framework**: LangChain 0.0.305
- **Language**: Python 3.9+

---

Built with coding assistance from [Claude Code](https://claude.ai/claude-code).
