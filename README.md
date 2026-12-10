# 3D-TopicModelling

Topic modelling on Indonesian online news about **BBM** (fuel prices), done in a single Google Colab notebook. Articles are scraped with Scrapy, run through a standard NLP pipeline (cleaning, wordclouds, NER, sentiment), then clustered in 3D with sentence embeddings + UMAP + HDBSCAN.

The notebook itself is [`Scraping_Online_News.ipynb`](Scraping_Online_News.ipynb) (markdown cells are in Indonesian, written for Colab).

## Pipeline

1. **Scraping** – clones [binsarjr/news-scraper](https://github.com/binsarjr/news-scraper) and runs its Scrapy crawlers (CNN Indonesia, IDN Times) with keyword arguments like `keyword=bbm` / `keyword=ikn`, writing CSVs.
2. **Cleaning** – lowercase titles, drop duplicate links, keep only articles whose title mentions "bbm".
3. **Wordclouds** – tokenized titles minus NLTK stopwords, rendered with `wordcloud`.
4. **NER** – [`cahya/bert-base-indonesian-NER`](https://huggingface.co/cahya/bert-base-indonesian-NER) pulls out person names and locations, each getting its own wordcloud.
5. **Sentiment** – [`mdhugol/indonesia-bert-sentiment-classification`](https://huggingface.co/mdhugol/indonesia-bert-sentiment-classification) labels each article positive / neutral / negative, then matplotlib plots the monthly counts from 2022 onward.
6. **Topic modelling** – titles + content embedded with [`LazarusNLP/all-indo-e5-small-v4`](https://huggingface.co/LazarusNLP/all-indo-e5-small-v4), reduced with UMAP (a 2D grid sweep over `n_neighbors` from 2 to 100 picks the settings), clustered with HDBSCAN after a grid search over `min_cluster_size` and `min_samples`. The result is a plotly 3D scatter where every point is one news article, colored by cluster, with the article title on hover.

## The 3D topic map

UMAP down to 3 components (`n_neighbors=10`, `min_dist=0.001`), then HDBSCAN (`min_cluster_size=7`, `min_samples=5`):

![UMAP 3D scatter colored by HDBSCAN cluster](figures/umap3d_clusters.png)

GitHub renders notebooks without JavaScript, so plotly charts in the notebook above only show their static PNG fallback here. Two ways to get the interactive version (rotate, zoom, hover for article titles):

- open [`figures/umap3d_clusters.html`](figures/umap3d_clusters.html) after downloading it (self-contained, needs internet for plotly.js from CDN), or
- run the notebook in Colab / Jupyter — the cells regenerate the live plotly figure.

## Running it

The notebook was written for Colab (it uses `%cd /content/...` and `!pip install` inline), so the easiest path is opening it there. Everything installs itself inside the notebook; the transformer models are large, so a GPU runtime keeps NER and sentiment from crawling.

To run locally instead, `pip install -r requirements.txt` first, and expect to adjust the `/content` paths. The scraped CSVs aren't committed — the crawler generates them at runtime (see `.gitignore`).

## Credits

- Scraper: [binsarjr/news-scraper](https://github.com/binsarjr/news-scraper)
- Indonesian NER: cahya/bert-base-indonesian-NER
- Indonesian sentiment: mdhugol/indonesia-bert-sentiment-classification
- Indonesian sentence embeddings: LazarusNLP/all-indo-e5-small-v4
