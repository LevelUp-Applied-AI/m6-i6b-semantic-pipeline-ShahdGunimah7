"""
Challenge Extensions for Module 6 Week B Semantic Pipeline

Includes:
Tier 1 - Hybrid Search
Tier 2 - Entity-Aware Search
Tier 3 - Scalable Indexer/Searcher Architecture
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from semantic_pipeline import (
    load_and_preprocess,
    run_ner,
    compute_embeddings,
    semantic_search,
    enrich_with_entities,
)


# ---------------------------------------------------------------------
# Tier 1 - Hybrid Search
# ---------------------------------------------------------------------

def keyword_search_tfidf(query, corpus_texts, top_k=5):
    """Run TF-IDF keyword search over the corpus."""
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)
    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [(corpus_texts[i], float(scores[i])) for i in top_indices]


def hybrid_search(query_text, query_embedding, corpus_embeddings, corpus_texts,
                  alpha=0.5, top_k=5):
    """
    Combine semantic search and TF-IDF keyword search.

    hybrid_score = alpha * semantic_score + (1 - alpha) * tfidf_score
    """
    query_embedding = np.asarray(query_embedding)
    corpus_embeddings = np.asarray(corpus_embeddings)

    semantic_scores = (
        corpus_embeddings @ query_embedding /
        (
            np.linalg.norm(corpus_embeddings, axis=1) *
            np.linalg.norm(query_embedding) + 1e-10
        )
    )

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)
    query_vector = vectorizer.transform([query_text])
    tfidf_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

    hybrid_scores = alpha * semantic_scores + (1 - alpha) * tfidf_scores

    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

    return [
        {
            "text": corpus_texts[i],
            "semantic_score": float(semantic_scores[i]),
            "tfidf_score": float(tfidf_scores[i]),
            "hybrid_score": float(hybrid_scores[i]),
        }
        for i in top_indices
    ]


def compare_hybrid_alphas(query, tokenizer, model, corpus_embeddings, corpus_texts):
    """Run hybrid search with several alpha values."""
    query_embedding = compute_embeddings([query], tokenizer, model)[0]

    alpha_values = [0.3, 0.5, 0.7, 1.0]
    comparison = {}

    for alpha in alpha_values:
        comparison[alpha] = hybrid_search(
            query,
            query_embedding,
            corpus_embeddings,
            corpus_texts,
            alpha=alpha,
            top_k=5
        )

    return comparison


# ---------------------------------------------------------------------
# Tier 2 - Entity-Aware Search
# ---------------------------------------------------------------------

def semantic_search_with_entity_type_filter(query_embedding, corpus_embeddings,
                                            corpus_texts, entity_df,
                                            entity_type, top_k=5):
    """
    Run semantic search, then keep only results containing a selected entity type.

    Example entity types:
    ORG, GPE, PERSON, LOC, DATE, NORP
    """
    initial_results = semantic_search(
        query_embedding,
        corpus_embeddings,
        corpus_texts,
        top_k=len(corpus_texts)
    )

    enriched = enrich_with_entities(initial_results, entity_df, corpus_texts)

    filtered = []
    for result in enriched:
        has_entity_type = any(
            entity["label"] == entity_type
            for entity in result["entities"]
        )

        if has_entity_type:
            filtered.append(result)

        if len(filtered) == top_k:
            break

    return filtered


def semantic_search_with_entity_boost(query_embedding, corpus_embeddings,
                                      corpus_texts, entity_df,
                                      target_entity, boost=0.10, top_k=5):
    """
    Boost results that mention a specific entity.

    Example:
    target_entity="IPCC"
    """
    query_embedding = np.asarray(query_embedding)
    corpus_embeddings = np.asarray(corpus_embeddings)

    base_scores = (
        corpus_embeddings @ query_embedding /
        (
            np.linalg.norm(corpus_embeddings, axis=1) *
            np.linalg.norm(query_embedding) + 1e-10
        )
    )

    boosted_results = []

    for idx, text in enumerate(corpus_texts):
        rows = entity_df[entity_df["text_index"] == idx]

        entities = [
            {"text": row["entity_text"], "label": row["entity_label"]}
            for _, row in rows.iterrows()
        ]

        contains_target = any(
            target_entity.lower() in entity["text"].lower()
            for entity in entities
        )

        final_score = float(base_scores[idx])
        if contains_target:
            final_score += boost

        boosted_results.append({
            "text": text,
            "similarity": float(base_scores[idx]),
            "boosted_similarity": final_score,
            "entities": entities,
            "boosted": contains_target,
        })

    boosted_results.sort(
        key=lambda item: item["boosted_similarity"],
        reverse=True
    )

    return boosted_results[:top_k]


# ---------------------------------------------------------------------
# Tier 3 - Scalable Architecture
# ---------------------------------------------------------------------

class Indexer:
    """
    Builds and saves a reusable semantic index.

    Stores:
    - embeddings.npy
    - corpus.json
    - entities.json
    """

    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model

    def build_index(self, corpus_df):
        """Compute embeddings and entities for a corpus."""
        corpus_texts = corpus_df["text"].tolist()

        print("Running NER...")
        entity_df = run_ner(corpus_texts)

        print("Computing embeddings...")
        embeddings = compute_embeddings(corpus_texts, self.tokenizer, self.model)

        return {
            "texts": corpus_texts,
            "embeddings": embeddings,
            "entities": entity_df,
        }

    def save_index(self, index, output_dir="semantic_index"):
        """Save index files to disk."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        np.save(output_path / "embeddings.npy", index["embeddings"])

        with open(output_path / "corpus.json", "w", encoding="utf-8") as f:
            json.dump(index["texts"], f, ensure_ascii=False, indent=2)

        index["entities"].to_json(
            output_path / "entities.json",
            orient="records",
            force_ascii=False,
            indent=2
        )

        print(f"Index saved to {output_path}")

    def load_index(self, index_dir="semantic_index"):
        """Load a saved semantic index."""
        index_path = Path(index_dir)

        embeddings = np.load(index_path / "embeddings.npy")

        with open(index_path / "corpus.json", "r", encoding="utf-8") as f:
            texts = json.load(f)

        entities = pd.read_json(index_path / "entities.json")

        return {
            "texts": texts,
            "embeddings": embeddings,
            "entities": entities,
        }

    def add_documents(self, index, new_texts):
        """Add new documents without recomputing old embeddings."""
        start_idx = len(index["texts"])

        new_embeddings = compute_embeddings(
            new_texts,
            self.tokenizer,
            self.model
        )

        new_entities = run_ner(new_texts)
        new_entities["text_index"] = new_entities["text_index"] + start_idx

        index["texts"].extend(new_texts)
        index["embeddings"] = np.vstack([
            index["embeddings"],
            new_embeddings
        ])

        index["entities"] = pd.concat(
            [index["entities"], new_entities],
            ignore_index=True
        )

        return index


class Searcher:
    """
    Searches a pre-built semantic index.
    """

    def __init__(self, tokenizer, model, index_dir="semantic_index"):
        self.tokenizer = tokenizer
        self.model = model
        self.index = self.load_index(index_dir)

    def load_index(self, index_dir):
        index_path = Path(index_dir)

        embeddings = np.load(index_path / "embeddings.npy")

        with open(index_path / "corpus.json", "r", encoding="utf-8") as f:
            texts = json.load(f)

        entities = pd.read_json(index_path / "entities.json")

        return {
            "texts": texts,
            "embeddings": embeddings,
            "entities": entities,
        }

    def search(self, query, top_k=5):
        """Search using pre-computed corpus embeddings."""
        query_embedding = compute_embeddings(
            [query],
            self.tokenizer,
            self.model
        )[0]

        results = semantic_search(
            query_embedding,
            self.index["embeddings"],
            self.index["texts"],
            top_k=top_k
        )

        return enrich_with_entities(
            results,
            self.index["entities"],
            self.index["texts"]
        )


# ---------------------------------------------------------------------
# Demo Runner
# ---------------------------------------------------------------------

def run_challenge_demo():
    from transformers import AutoTokenizer, AutoModel

    print("Loading corpus...")
    df = load_and_preprocess("data/climate_articles.csv")
    corpus_texts = df["text"].tolist()

    print("Loading DistilBERT...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    print("Building base pipeline artifacts...")
    entity_df = run_ner(corpus_texts)
    corpus_embeddings = compute_embeddings(corpus_texts, tokenizer, model)

    with open("data/example_queries.txt", encoding="utf-8") as f:
        queries = [line.strip() for line in f if line.strip()]

    # Tier 1
    print("\n" + "=" * 80)
    print("Tier 1 - Hybrid Search")
    print("=" * 80)

    for query in queries:
        print(f"\nQuery: {query}")
        comparison = compare_hybrid_alphas(
            query,
            tokenizer,
            model,
            corpus_embeddings,
            corpus_texts
        )

        for alpha, results in comparison.items():
            print(f"\nAlpha = {alpha}")
            for rank, result in enumerate(results, start=1):
                print(
                    f"{rank}. Hybrid={result['hybrid_score']:.4f} | "
                    f"Semantic={result['semantic_score']:.4f} | "
                    f"TF-IDF={result['tfidf_score']:.4f}"
                )
                print(f"   {result['text'][:140]}...")

    # Tier 2
    print("\n" + "=" * 80)
    print("Tier 2 - Entity-Aware Search")
    print("=" * 80)

    first_query = queries[0]
    first_query_embedding = compute_embeddings([first_query], tokenizer, model)[0]

    print(f"\nEntity Type Filter Demo")
    print(f"Query: {first_query}")
    print("Filter: ORG")

    org_filtered = semantic_search_with_entity_type_filter(
        first_query_embedding,
        corpus_embeddings,
        corpus_texts,
        entity_df,
        entity_type="ORG",
        top_k=5
    )

    for rank, result in enumerate(org_filtered, start=1):
        print(f"\n{rank}. Score: {result['similarity']:.4f}")
        print(f"Text: {result['text'][:140]}...")
        print(f"Entities: {result['entities'][:5]}")

    print(f"\nEntity Boost Demo")
    print(f"Query: {first_query}")
    print("Boost Entity: IPCC")

    boosted = semantic_search_with_entity_boost(
        first_query_embedding,
        corpus_embeddings,
        corpus_texts,
        entity_df,
        target_entity="IPCC",
        boost=0.10,
        top_k=5
    )

    for rank, result in enumerate(boosted, start=1):
        print(
            f"\n{rank}. Base={result['similarity']:.4f} | "
            f"Boosted={result['boosted_similarity']:.4f} | "
            f"Was Boosted={result['boosted']}"
        )
        print(f"Text: {result['text'][:140]}...")
        print(f"Entities: {result['entities'][:5]}")

    # Tier 3
    print("\n" + "=" * 80)
    print("Tier 3 - Scalable Indexer/Searcher")
    print("=" * 80)

    indexer = Indexer(tokenizer, model)

    start = time.time()
    index = indexer.build_index(df)
    build_time = time.time() - start

    indexer.save_index(index, output_dir="semantic_index")

    searcher = Searcher(tokenizer, model, index_dir="semantic_index")

    start = time.time()
    search_results = searcher.search(queries[0], top_k=5)
    query_time = time.time() - start

    print(f"\nIndex build time: {build_time:.2f} seconds")
    print(f"Pre-computed index query time: {query_time:.2f} seconds")

    print(f"\nSearcher Demo Query: {queries[0]}")
    for rank, result in enumerate(search_results, start=1):
        print(f"\n{rank}. Score: {result['similarity']:.4f}")
        print(f"Text: {result['text'][:140]}...")
        print(f"Entities: {result['entities'][:5]}")


if __name__ == "__main__":
    run_challenge_demo()