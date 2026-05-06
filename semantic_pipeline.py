"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing."""
    df = pd.read_csv(filepath)

    if "text" not in df.columns:
        raise ValueError("Dataset must contain a 'text' column.")

    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].copy()

    if "language" in df.columns:
        df = df[df["language"].astype(str).str.lower().isin(["en", "english"])].copy()

    df = df.reset_index(drop=True)
    return df


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy."""
    nlp = spacy.load("en_core_web_sm")

    rows = []
    for i, text in enumerate(texts):
        doc = nlp(text)
        for ent in doc.ents:
            rows.append({
                "text_index": i,
                "entity_text": ent.text,
                "entity_label": ent.label_
            })

    return pd.DataFrame(rows, columns=["text_index", "entity_text", "entity_label"])


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts."""
    import torch

    embeddings = []

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = model(**inputs)

        last_hidden_state = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1)

        masked_embeddings = last_hidden_state * attention_mask
        summed = masked_embeddings.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)

        mean_pooled = summed / counts
        embeddings.append(mean_pooled.squeeze(0).cpu().numpy())

    return np.vstack(embeddings)


def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity."""
    query = np.asarray(query)
    corpus_embeddings = np.asarray(corpus_embeddings)

    query_norm = np.linalg.norm(query)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1)

    similarities = corpus_embeddings @ query / (corpus_norms * query_norm + 1e-10)

    top_k = min(top_k, len(corpus_texts))
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [(corpus_texts[i], float(similarities[i])) for i in top_indices]


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities."""
    enriched_results = []

    text_to_index = {text: i for i, text in enumerate(corpus_texts)}

    for text, score in search_results:
        text_index = text_to_index.get(text)

        if text_index is None:
            entities = []
        else:
            matching_entities = entity_df[entity_df["text_index"] == text_index]
            entities = [
                {"text": row["entity_text"], "label": row["entity_label"]}
                for _, row in matching_entities.iterrows()
            ]

        enriched_results.append({
            "text": text,
            "similarity": float(score),
            "entities": entities
        })

    return enriched_results


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline demonstration on example queries."""
    results = {}
    corpus_texts = corpus_df["text"].tolist()

    for query in queries:
        query_embedding = compute_embeddings([query], tokenizer, model)[0]
        search_results = semantic_search(
            query_embedding,
            embeddings,
            corpus_texts,
            top_k=5
        )
        enriched = enrich_with_entities(search_results, entity_df, corpus_texts)
        results[query] = enriched

    return results


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    df = load_and_preprocess("data/climate_articles.csv")
    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} entities")

        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()

        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        with open("data/example_queries.txt", encoding="utf-8") as f:
            queries = [line.strip() for line in f if line.strip()]

        if embs is not None and entities is not None:
            results = demonstrate_pipeline(
                df, entities, embs, queries, tokenizer, model
            )

            if results:
                for q, enriched in results.items():
                    print("\n" + "=" * 80)
                    print(f"Query: {q}")
                    print("=" * 80)

                    for rank, r in enumerate(enriched[:5], start=1):
                        print(f"\nResult #{rank}")
                        print(f"Score: {r['similarity']:.4f}")
                        print(f"Text: {r['text'][:250]}...")

                        top_entities = r["entities"][:5]
                        if top_entities:
                            print("Entities:")
                            for ent in top_entities:
                                print(f"  - {ent['text']} ({ent['label']})")
                        else:
                            print("Entities: None")