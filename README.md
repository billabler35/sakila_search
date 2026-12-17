# Sakila Local AI Search (Air-Gapped RAG Pipeline)

A 100% offline, air-gapped Retrieval-Augmented Generation (RAG) proof of concept that migrates the classic relational **MySQL Sakila** database into **PostgreSQL** with `pgvector` and runs semantic search + natural-language Q&A using local open-weight models—all on CPU-only hardware with zero cloud dependencies.

## Architecture & Highlights
* **Database-First Migration:** Converts the relational MySQL `sakila` schema and dataset into PostgreSQL, combining standard relational SQL analytics with vector similarity search (`pgvector`).
* **True Air-Gapped Execution:** Runs completely offline with networking disabled (`nmcli networking off`). No external API keys, per-seat licensing fees, or data egress.
* **Lightweight CPU-Only Footprint:** Engineered to run smoothly on repurposing/older hardware without a dedicated NVIDIA GPU.

## Hardware & Environment
Tested on an Intel MacBook Pro running Linux Mint:
* **Machine:** Apple MacBookPro16,2 (2020 13-inch Intel)
* **OS:** Linux Mint 22.3 Zena (Kernel `7.3.7-1-t2-noble` x86_64)
* **CPU:** Quad-core Intel Core i5-1038NG7 (up to 3.8 GHz)
* **GPU:** Integrated Intel Iris Plus Graphics G7 (No NVIDIA/discrete GPU)
* **Memory:** 16 GiB RAM + 8.0 GiB Swap
* **Storage:** 466 GiB NVMe SSD

## Tech Stack
* **Database:** PostgreSQL + `pgvector` (migrated from MySQL `sakila`)
* **Embeddings:** `BAAI/bge-small-en-v1.5` (local weights via Hugging Face / `sentence-transformers`)
* **Local LLM:** Ollama (`gemma3:4b`)
* **Language:** Python 3 (`psycopg2`, `ollama`, `python-dotenv`)

---

## Relational SQL Verification (PostgreSQL)
Before enabling vector search, the migrated `sakila` schema was validated using standard multi-table relational joins:

```sql
SELECT 
    f.title, 
    c.name AS category, 
    f.rating, 
    COUNT(r.rental_id) AS total_rentals, 
    SUM(p.amount) AS total_revenue 
FROM film f 
JOIN film_category fc ON f.film_id = fc.film_id 
JOIN category c ON fc.category_id = c.category_id 
JOIN inventory i ON f.film_id = i.film_id 
JOIN rental r ON i.inventory_id = r.inventory_id 
JOIN payment p ON r.rental_id = p.rental_id 
GROUP BY f.film_id, f.title, c.name, f.rating 
ORDER BY total_revenue DESC 
LIMIT 10;
```

**Output:**
```text
       title       |  category   | rating | total_rentals | total_revenue 
-------------------+-------------+--------+---------------+---------------
 TELEGRAPH VOYAGE  | Music       | PG     |            27 |        231.73
 WIFE TURN         | Documentary | NC-17  |            31 |        223.69
 ZORRO ARK         | Comedy      | NC-17  |            31 |        214.69
 GOODFELLAS SALUTE | Sci-Fi      | PG     |            31 |        209.69
 SATURDAY LAMBS    | Sports      | G      |            28 |        204.72
 TITANS JERK       | Sci-Fi      | PG     |            29 |        201.71
 TORQUE BOUND      | Drama       | G      |            27 |        198.72
 HARRY IDAHO       | Drama       | PG-13  |            30 |        195.70
 INNOCENT USUAL    | Foreign     | PG-13  |            26 |        191.74
 HUSTLER PARTY     | Comedy      | NC-17  |            22 |        190.78
(10 rows)
```

---

## Semantic Search & Local LLM Demo (`sakila_search.py`)
`sakila_search.py` embeds user queries locally, retrieves the top semantic matches from PostgreSQL via `pgvector`, and grounds the Ollama LLM response strictly in the returned database records:

```text
(venv) $ python sakila_search.py
Loading local embedding model...
Loading weights: 100%|███████████████████████████| 199/199 [00:00<00:00, 8135.55it/s]
All films already have embeddings.

Enter a movie search query (or 'quit' to exit): movie with horses in it

Searching Sakila for: 'movie with horses in it'

Top Matching Films:
  [0.7223] STALLION SUNDANCE: A Fast-Paced Tale of a Car And a Dog who must Outgun a A Shark in Australia
  [0.7088] SANTA PARIS: A Emotional Documentary of a Moose And a Car who must Redeem a Mad Cow in A Baloon Factory
  [0.7018] LEATHERNECKS DWARFS: A Fateful Reflection of a Dog And a Mad Cow who must Outrace a Teacher in An Abandoned Mine Shaft

AI Recommendation:
Here’s a concise response based solely on the provided movie descriptions:

All three movies feature horses – a shark, a moose, and a dog – within their narratives. The films present distinct stories involving these animals and their respective challenges.
```

---

## Proving Air-Gapped / Offline Execution
To verify zero network dependency during embedding generation, vector retrieval, and LLM inference, networking was disabled at the OS level prior to running `sakila_search.py`:

```bash
# 1. Disable all network interfaces
nmcli networking off

# 2. Confirm offline status
nmcli general status && ping -c 2 8.8.8.8
```

**Verification Output:**
```text
STATE   CONNECTIVITY  WIFI-HW  WIFI     WWAN-HW  WWAN    
asleep  none          enabled  enabled  missing  enabled 
ping: connect: Network is unreachable
```

---

## Quick Start

1. **Clone the repository and activate a virtual environment:**
   ```bash
   git clone https://github.com
   cd sakila_search
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Create a `.env` file with your local PostgreSQL credentials:**
   ```env
   DB_NAME=sakila
   DB_USER=postgres
   DB_PASSWORD=your_password_here
   DB_HOST=localhost
   DB_PORT=5432
   ```

3. **Pull the local LLM via Ollama and run the search CLI:**
   ```bash
   ollama pull gemma3:4b
   python sakila_search.py
   ```
