#!/usr/bin/env python3
"""Topic modeling of phone reviews with NLTK and gensim LDA.

Converted from natural-language-processing/whouston-NLP-project.ipynb, a course
project from the Simplilearn/IBM Postgraduate Certificate in AI Engineering.

The reviews are cleaned (lowercase, tokenize, part-of-speech tag, keep nouns,
lemmatize, drop stop words and punctuation), then grouped into topics with LDA.
The notebook first trained a 12-topic model and then a 6-topic model, and scored
both with c_v coherence.

Example:
    python natural-language-processing/topic_model_reviews.py
"""

import argparse
import pathlib
import sys
import zipfile


def parse_args(argv=None):
    here = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run the LDA topic modeling from the NLP notebook.")
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=here / "k8s-csv.csv",
        help="Review CSV, or the .zip that contains it (default: k8s-csv.csv next to this script).",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("outputs") / "natural-language-processing",
        help="Where the topic tables are written.",
    )
    parser.add_argument("--first-topics", type=int, default=12, help="Topics in the first LDA model (notebook: 12).")
    parser.add_argument("--topics", type=int, default=6, help="Topics in the second, 'optimal' LDA model (notebook: 6).")
    parser.add_argument("--passes", type=int, default=15, help="LDA passes (notebook: 15).")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Optional random seed for LDA. The notebook set none, so results vary between runs. "
            "Set a seed to make runs repeatable."
        ),
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not download NLTK data (use it if the data is already installed).",
    )
    return parser.parse_args(argv)


def read_csv(file_path, pd):
    """Read a CSV, or the first CSV inside a zip archive, as in the notebook."""
    file_path = str(file_path)
    if file_path.endswith(".zip"):
        with zipfile.ZipFile(file_path, "r") as zip_ref:
            # Skip macOS metadata entries such as __MACOSX/._k8s-csv.csv.
            csv_names = [
                n for n in zip_ref.namelist()
                if n.lower().endswith(".csv") and not n.startswith("__MACOSX/")
            ]
            if not csv_names:
                sys.exit(f"No CSV file found inside {file_path}")
            with zip_ref.open(csv_names[0]) as file:
                df = pd.read_csv(file)
    else:
        df = pd.read_csv(file_path)
    return df


def download_nltk_data(nltk):
    for package in [
        "popular",
        "punkt_tab",
        "punkt",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
        "stopwords",
        "wordnet",
    ]:
        nltk.download(package, quiet=True)


# Topic labels (manual interpretation of top words), copied from the notebook.
# They are attached by topic number, and LDA topic numbers can change between runs.
TOPIC_LABELS = [
    "Product Value and Features",      # Topic 0
    "Battery and Heating Issues",      # Topic 1
    "Product Delivery and Service",    # Topic 2
    "Phone Model and Updates",         # Topic 3
    "Camera and Phone Quality",        # Topic 4
    "Phone Purchase and Returns",      # Topic 5
]


def extract_top_terms(topics, num_terms=10):
    """Extract top terms from print_topics() output, as in the notebook."""
    topics_data = []
    for topic_id, terms in topics:
        top_terms = [term.split("*")[1].strip('"') for term in terms.split(" + ")][:num_terms]
        label = TOPIC_LABELS[topic_id] if topic_id < len(TOPIC_LABELS) else f"Topic {topic_id}"
        topics_data.append([topic_id, label, ", ".join(top_terms)])
    return topics_data


def main(argv=None):
    args = parse_args(argv)
    if not args.data.is_file():
        sys.exit(f"Data file not found: {args.data}")

    import nltk
    import pandas as pd

    if not args.skip_download:
        download_nltk_data(nltk)

    from nltk import pos_tag
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from gensim import corpora
    from gensim.models import CoherenceModel, LdaModel

    df = read_csv(args.data, pd)
    print(df)
    print(f"{len(df)} reviews")

    # Extract the text from the second column
    reviews_list = df.iloc[:, 1].str.lower().tolist()

    # Tokenization
    tokenized_reviews = [word_tokenize(review) for review in reviews_list]
    print(tokenized_reviews[0])

    # POS tagging
    words = nltk.corpus.words.words()
    tagged_reviews = [pos_tag(review) for review in tokenized_reviews]
    print(f"Total number of words in the  vocab {len(words)}")
    print(tagged_reviews[0])

    # Filter for only nouns (NN, NNS, NNP, NNPS)
    nouns_list = []
    for tagged_review in tagged_reviews:
        nouns_in_review = [word for word, tag in tagged_review if tag.startswith("NN")]
        nouns_list.append(nouns_in_review)
    print(nouns_list[0])

    # Noun POS tags: 'NN' (singular), 'NNS' (plural), 'NNP' (proper singular), 'NNPS' (proper plural)
    noun_tags = ["NN", "NNS", "NNP", "NNPS"]

    # Lemmatize and remove stopwords and punctuation
    lemmatizer = nltk.stem.WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))
    punctuation = set([".", ",", "!", "?", ";", ":", "(", ")", "-", "_", '"', "'"])

    cleaned_reviews = []
    for tagged_review in tagged_reviews:
        cleaned_review = [
            lemmatizer.lemmatize(word.lower())  # Lemmatize and convert to lowercase
            for word, tag in tagged_review
            if tag in noun_tags and word.lower() not in stop_words and word not in punctuation
        ]
        cleaned_reviews.append(cleaned_review)

    # Create a dictionary and corpus for topic modeling
    dictionary = corpora.Dictionary(cleaned_reviews)
    corpus = [dictionary.doc2bow(review) for review in cleaned_reviews]
    print(f"Dictionary size: {len(dictionary)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lda_kwargs = {} if args.seed is None else {"random_state": args.seed}

    # Build the first LDA model (12 topics in the notebook)
    lda_model = LdaModel(corpus, num_topics=args.first_topics, id2word=dictionary, passes=args.passes, **lda_kwargs)
    lines = []
    for idx, topic in lda_model.print_topics(num_words=20):
        line = f"Topic {idx}: {topic}"
        print(line)
        print("\n")
        lines.append(line)

    # Coherence score using the 'c_v' metric
    coherence_model_lda = CoherenceModel(
        model=lda_model, texts=cleaned_reviews, dictionary=dictionary, coherence="c_v"
    )
    coherence_lda = coherence_model_lda.get_coherence()
    print(f"Coherence Score (c_v): {coherence_lda}")
    (args.output_dir / f"lda_{args.first_topics}_topics.txt").write_text(
        "\n".join(lines) + f"\n\nCoherence Score (c_v): {coherence_lda}\n"
    )

    # Recreate the LDA model with the optimal number of topics (6)
    lda_model_optimal = LdaModel(corpus, num_topics=args.topics, id2word=dictionary, passes=args.passes, **lda_kwargs)

    # Print out the top terms for each topic
    topics = lda_model_optimal.print_topics(num_words=20)
    for topic in topics:
        print(topic)

    # Coherence score using the 'c_v' metric
    coherence_model_optimal = CoherenceModel(
        model=lda_model_optimal, texts=cleaned_reviews, dictionary=dictionary, coherence="c_v"
    )
    coherence_optimal = coherence_model_optimal.get_coherence()
    print(f"Coherence Score (c_v) for Optimal Model: {coherence_optimal}")

    # Table of topics with the notebook's manual labels
    topics_data = extract_top_terms(topics)
    df_topics = pd.DataFrame(topics_data, columns=["Topic", "Topic Name (notebook label)", "Top 10 Terms"])
    print(df_topics.to_string(index=False))
    table_path = args.output_dir / f"lda_{args.topics}_topics.csv"
    df_topics.to_csv(table_path, index=False)
    with open(args.output_dir / f"lda_{args.topics}_topics_summary.txt", "w") as f:
        for topic in topics:
            f.write(f"{topic}\n")
        f.write(f"\nCoherence Score (c_v) for Optimal Model: {coherence_optimal}\n")
    print(f"Saved results in {args.output_dir}")


if __name__ == "__main__":
    main()
