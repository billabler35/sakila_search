import ollama
import psycopg
import os
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# 1. Load your local Hugging Face embedding model (384 dimensions)
print("Loading local embedding model...")
embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", local_files_only=True)

# 2. Connect to local PostgreSQL
load_dotenv()
DB_CONN = os.environ["DB_CONN"]

with psycopg.connect(DB_CONN) as conn:
    register_vector(conn)

    with conn.cursor() as cur:
        # 3. Fetch films that do not have an embedding yet
        cur.execute("SELECT film_id, title, description FROM film WHERE embedding IS NULL;")
        rows = cur.fetchall()

        if rows:
            print(f"Generating offline embeddings for {len(rows)} Sakila films...")
            for film_id, title, description in rows:
                text_to_embed = f"{title}: {description}"
                vector = embed_model.encode(text_to_embed).tolist()
                cur.execute(
                    "UPDATE film SET embedding = %s WHERE film_id = %s;",
                    (vector, film_id)
                )
            conn.commit()
            print("All embeddings saved to PostgreSQL!")
        else:
            print("All films already have embeddings.")

        # 4. Run a semantic similarity search using cosine distance (<=>)
        while True:
            query = input("\nEnter a movie search query (or 'quit' to exit): ").strip()
            if query.lower() in ("quit", "exit", "q"):
                break
            if not query:
                continue

            print(f"\nSearching Sakila for: '{query}'")
            query_vector = embed_model.encode(query).tolist()

            cur.execute(
                """
                SELECT title, description, 1 - (embedding <=> %s::vector) AS similarity
                FROM film
                ORDER BY embedding <=> %s::vector
                LIMIT 3;
                """,
                (query_vector, query_vector)
            )

            results = cur.fetchall()
            print("\nTop Matching Films:")
            context_lines = []
            for title, desc, score in results:
                print(f"- [{score:.4f}] {title}: {desc}")
                context_lines.append(f"{title}: {desc}")

            prompt = (
                "Based ONLY on these three movies, pick the best match (or note if all three fit equally) "
                "in 2 concise sentences without making up facts:\n"
                + "\n".join(context_lines)
                + f"\n\nUser query: '{query}'"
            )

            print("\nAI Recommendation:")

            stream = ollama.chat(
                model="olmo2:13b",
                messages=[
                    {"role": "system", "content": "Answer strictly using the provided database context."},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
                options={
                    "num_predict": 100,   # Caps output length so generation stops promptly
                    "num_ctx": 1024,      # Reduces KV-cache RAM & speeds up CPU prompt eval
                    "temperature": 0.2    # Keeps OLMo factual to the 3 descriptions
                }
            )

            for chunk in stream:
                print(chunk["message"]["content"], end="", flush=True)
            print()  # Clean newline before the next input() prompt
