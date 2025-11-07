# YouTube Recommender (Demo)

This is a simplified demo of a **YouTube-style recommendation pipeline**.

Components:
- User & item embeddings (two-tower retrieval model)
- Ranking model (Wide & Deep)
- Synthetic data for testing

##  Run locally

```bash
pip install -r requirements.txt
python src/pipeline.py
