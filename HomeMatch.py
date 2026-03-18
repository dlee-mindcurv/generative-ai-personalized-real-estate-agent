"""
HomeMatch - Personalized Real Estate Listing Application
Future Homes Realty

This application uses LLMs and vector databases to generate real estate listings,
perform semantic search based on buyer preferences, and create personalized
listing descriptions.
"""

import os
import json
import re

os.environ["OPENAI_API_KEY"] = "voc-412387529126677456604869b2cfa02d1606.01833628"
os.environ["OPENAI_API_BASE"] = "https://openai.vocareum.com/v1"

from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma


# --- LLM Setup ---
llm = OpenAI(model_name="gpt-3.5-turbo-instruct", temperature=0.7, max_tokens=2000)
personalization_llm = OpenAI(model_name="gpt-3.5-turbo-instruct", temperature=0.2, max_tokens=1000)


# --- Step 1: Generate Real Estate Listings ---

LISTING_PROMPT = PromptTemplate(
    input_variables=["num_listings"],
    template="""Generate {num_listings} diverse and realistic real estate listings as a JSON array.
Each listing must be a JSON object with these exact keys:
- "neighborhood": name of the neighborhood
- "price": price as a string like "$800,000"
- "bedrooms": number of bedrooms (integer)
- "bathrooms": number of bathrooms (integer)
- "house_size": size as a string like "2,000 sqft"
- "description": a detailed 3-4 sentence description of the property
- "neighborhood_description": a 2-3 sentence description of the neighborhood

Make the listings diverse: vary the neighborhoods, prices ($300k-$2M), sizes, styles,
and features. Include a mix of urban, suburban, and eco-friendly properties.

Return ONLY a valid JSON array, no other text.""",
)


def generate_listings(llm, num_listings=10):
    """Generate real estate listings using the LLM in batches."""
    all_listings = []
    batch_size = 5

    for i in range(0, num_listings, batch_size):
        current_batch = min(batch_size, num_listings - i)
        prompt_text = LISTING_PROMPT.format(num_listings=current_batch)

        for attempt in range(3):
            try:
                response = llm(prompt_text)
                # Strip markdown fences if present
                cleaned = re.sub(r"```(?:json)?\s*", "", response).strip()
                cleaned = cleaned.rstrip("`").strip()
                listings = json.loads(cleaned)
                if isinstance(listings, list):
                    all_listings.extend(listings)
                    print(f"  Generated batch {i // batch_size + 1}: {len(listings)} listings")
                    break
            except (json.JSONDecodeError, Exception) as e:
                print(f"  Attempt {attempt + 1} failed: {e}")
                if attempt == 2:
                    print("  Warning: Could not parse batch, skipping.")

    print(f"Total listings generated: {len(all_listings)}")
    return all_listings


# --- Step 2: Save Listings to File ---

def save_listings(listings, filename="listings"):
    """Save listings to a human-readable text file."""
    with open(filename, "w") as f:
        for i, listing in enumerate(listings, 1):
            f.write(f"Listing {i}\n")
            f.write(f"Neighborhood: {listing['neighborhood']}\n")
            f.write(f"Price: {listing['price']}\n")
            f.write(f"Bedrooms: {listing['bedrooms']}\n")
            f.write(f"Bathrooms: {listing['bathrooms']}\n")
            f.write(f"House Size: {listing['house_size']}\n")
            f.write(f"\nDescription: {listing['description']}\n")
            f.write(f"\nNeighborhood Description: {listing['neighborhood_description']}\n")
            f.write("\n" + "-" * 60 + "\n\n")
    print(f"Listings saved to '{filename}'")


# --- Step 3: Create Vector Store ---

def create_vector_store(listings):
    """Create a ChromaDB vector store from the listings using HuggingFace embeddings."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    documents = []
    metadatas = []
    for listing in listings:
        # Combine all fields into a single searchable document
        doc = (
            f"Neighborhood: {listing['neighborhood']}. "
            f"Price: {listing['price']}. "
            f"Bedrooms: {listing['bedrooms']}. "
            f"Bathrooms: {listing['bathrooms']}. "
            f"House Size: {listing['house_size']}. "
            f"Description: {listing['description']} "
            f"Neighborhood Description: {listing['neighborhood_description']}"
        )
        documents.append(doc)
        metadatas.append({
            "neighborhood": listing["neighborhood"],
            "price": listing["price"],
            "bedrooms": listing["bedrooms"],
            "bathrooms": listing["bathrooms"],
            "house_size": listing["house_size"],
        })

    vector_store = Chroma.from_texts(
        texts=documents,
        embedding=embeddings,
        metadatas=metadatas,
    )
    print(f"Vector store created with {len(documents)} listings")
    return vector_store


# --- Step 4: Buyer Preferences ---

def get_buyer_preferences():
    """Return hardcoded buyer preferences as questions and answers."""
    questions = [
        "How big do you want your house to be?",
        "What are 3 most important things for you in choosing this property?",
        "Which amenities would you like?",
        "Which transportation options are important to you?",
        "How urban do you want your neighborhood to be?",
    ]
    answers = [
        "A comfortable three-bedroom house with a spacious kitchen and a cozy living room.",
        "A quiet neighborhood, good local schools, and convenient shopping options.",
        "A backyard for gardening, a two-car garage, and a modern, energy-efficient heating system.",
        "Easy access to a reliable bus line, proximity to a major highway, and bike-friendly roads.",
        "A balance between suburban tranquility and access to urban amenities like restaurants and theaters.",
    ]

    # Combine Q&A into a single preference string
    preference_parts = []
    for q, a in zip(questions, answers):
        preference_parts.append(f"Q: {q}\nA: {a}")

    buyer_preferences = "\n\n".join(preference_parts)
    return questions, answers, buyer_preferences


# --- Step 5: Semantic Search ---

def search_listings(vector_store, buyer_preferences, k=3):
    """Search the vector store for listings matching buyer preferences."""
    results = vector_store.similarity_search(buyer_preferences, k=k)
    print(f"Found {len(results)} matching listings")
    return results


# --- Step 6: Personalize Descriptions ---

PERSONALIZATION_PROMPT = PromptTemplate(
    input_variables=["listing", "preferences"],
    template="""You are a real estate agent personalizing a property listing for a specific buyer.

ORIGINAL LISTING (these are the facts — every detail below is fixed and must not be changed,
added to, or contradicted):
{listing}

BUYER PREFERENCES:
{preferences}

Rewrite ONLY the description and neighborhood description to emphasize aspects of THIS
SPECIFIC PROPERTY that align with the buyer's preferences.

STRICT RULES:
1. Do NOT change, add, or contradict any factual detail (price, bedrooms, bathrooms,
   house size, neighborhood name).
2. Do NOT mention features that are not in the original listing. If the buyer wants a
   backyard but the listing has none, do not mention a backyard.
3. Only highlight and reframe features that ACTUALLY EXIST in the listing.
4. If few features match the buyer's preferences, focus on the ones that do match and
   keep the description concise.

Personalized Description:""",
)


def personalize_listing(llm, listing_text, buyer_preferences):
    """Generate a personalized listing description using the LLM."""
    prompt_text = PERSONALIZATION_PROMPT.format(
        listing=listing_text,
        preferences=buyer_preferences,
    )
    response = llm(prompt_text)
    return response.strip()


# --- Main Flow ---

def main():
    print("=" * 60)
    print("HomeMatch - Personalized Real Estate Listings")
    print("=" * 60)

    # Step 1: Generate listings
    print("\n--- Generating Real Estate Listings ---")
    listings = generate_listings(llm, num_listings=10)

    if not listings:
        print("Error: No listings were generated. Exiting.")
        return

    # Step 2: Save listings to file
    print("\n--- Saving Listings ---")
    save_listings(listings, filename="listings")

    # Step 3: Create vector store
    print("\n--- Creating Vector Store ---")
    vector_store = create_vector_store(listings)

    # Step 4: Get buyer preferences
    print("\n--- Buyer Preferences ---")
    questions, answers, buyer_preferences = get_buyer_preferences()
    print(buyer_preferences)

    # Step 5: Semantic search
    print("\n--- Searching for Matching Listings ---")
    matched_listings = search_listings(vector_store, buyer_preferences, k=3)

    # Step 6: Personalize and display results
    print("\n--- Personalized Listing Descriptions ---")
    for i, doc in enumerate(matched_listings, 1):
        print(f"\n{'=' * 60}")
        print(f"MATCH {i}")
        print(f"{'=' * 60}")

        print(f"\nOriginal Listing:")
        print(doc.page_content)

        print(f"\nPersonalized Description:")
        personalized = personalize_listing(personalization_llm, doc.page_content, buyer_preferences)
        print(personalized)

    print(f"\n{'=' * 60}")
    print("HomeMatch complete!")


if __name__ == "__main__":
    main()
