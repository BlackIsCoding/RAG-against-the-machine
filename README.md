*This project has been created as part of the 42 curriculum by akoudri.*

# Description

**RAG against the machine** is a Retrieval-Augmented Generation (RAG) system developed to explore how large language models can use external knowledge sources to provide relevant and context-aware answers.

The project's main goal is to build a complete RAG pipeline that processes documentation and source code, retrieves relevant information, and uses a locally hosted language model to generate answers based on the retrieved content.

The system is divided into several main stages:

- **Ingestion:** Collects and processes documentation and source-code files.
- **Chunking:** Splits documents into smaller, manageable segments while preserving relevant structural information.
- **Indexing:** Builds searchable indexes to organize the processed chunks.
- **Retrieval:** Finds the most relevant chunks for a given query using lexical and semantic search techniques.
- **Generation:** Uses a local language model to generate answers based on the retrieved information.
- **Evaluation:** Measures retrieval quality using metrics such as Recall@k.

The project aims to understand and implement the fundamental concepts behind RAG systems, from document processing and information retrieval to context-based answer generation and performance evaluation.

## Instructions

### 1. Install

Run the following command to install `uv` and synchronize the project dependencies:

```bash
make install
```

### 2. Run

Display the available commands and instructions for using the system:

```bash
make run
```

This displays a manual explaining the available CLI commands and how to use them.

# Resources

## Articles and References

The following resources were used to understand the concepts behind the project:

- [GeeksforGeeks](https://www.geeksforgeeks.org/) — Used to understand the BM25 ranking algorithm and its mathematical formula.
- [Medium](https://medium.com/) — Multiple articles were consulted to understand Retrieval-Augmented Generation (RAG), its architecture, and its different components.

## AI Usage

ChatGPT was used as a learning and development assistant throughout the project.

Its assistance included:

- **Understanding concepts:** Explaining BM25, TF-IDF, IDF, semantic search, hybrid retrieval, and RAG concepts.
- **Mathematical explanations:** Breaking down the BM25 formula and explaining the purpose of each component.
- **Debugging:** Helping investigate Python errors and understand unexpected behavior.
- **Code review:** Discussing implementation logic, identifying potential edge cases, and suggesting improvements.

AI-generated suggestions were reviewed and tested during development. The implementation decisions and final code were handled by me.

# System Architecture

The project follows a Retrieval-Augmented Generation (RAG) architecture composed of several interconnected components. Each component is responsible for a specific stage of the pipeline, from processing raw documents to generating answers.

The pipeline consists of the following stages:

1. **Ingestion:** Collects documentation and source-code files and prepares them for processing.

2. **Chunking:** Splits the ingested documents into smaller segments to make information easier to index and retrieve.

3. **Indexing:** Builds a lexical search index using BM25. The index stores term statistics and their occurrences across document chunks to support relevance scoring.

4. **Retrieval:** Processes a user's query and uses the BM25 algorithm to calculate relevance scores for the indexed chunks. The chunks are then ranked according to their scores, and the top-k most relevant chunks are returned.

5. **Generation:** Passes the retrieved chunks and the original question to a locally hosted Qwen3-0.6B language model, which generates an answer using the retrieved information as context.

6. **Evaluation:** Evaluates retrieval quality by comparing the retrieved chunks against the expected sources using Recall@k and other evaluation metrics.

# Chunking Strategy

The chunking component is responsible for splitting documents into smaller segments that can be indexed and retrieved independently.

The project uses two approaches depending on the file type:

- **Markdown and text files:** Documents are split using a fixed maximum chunk size. An overlap of 20% of the maximum chunk size is maintained between consecutive chunks to preserve context and reduce information loss at chunk boundaries.
- **Python files:** A structure-aware approach is used to split source code while taking Python definitions such as classes and functions into consideration.

Each generated chunk is associated with metadata describing its original file path and character positions. This allows the system to identify where retrieved information originated.

The resulting chunks are then passed to the indexing component for BM25 indexing.

# Retrieval Method

The project uses BM25 (Best Matching 25), a probabilistic information retrieval algorithm, to identify and rank document chunks according to their relevance to a user's query.

When a query is submitted, it is tokenized and processed using the same text-processing approach applied during indexing.

For each query term, BM25 calculates a relevance score based on three main factors:

- **Term Frequency (TF):** Measures how frequently a query term appears in a chunk. BM25 uses term frequency saturation, meaning that additional occurrences contribute progressively less to the score.
- **Inverse Document Frequency (IDF):** Measures how informative a term is across the entire collection. Rare terms receive higher weights than frequently occurring terms.
- **Document Length Normalization:** Adjusts the score according to the chunk's length to avoid unfairly favoring longer chunks.

The final BM25 score is calculated by summing the contributions of all query terms for each chunk.

The implementation uses the following parameters:

- `k1 = 1.5`: Controls term frequency saturation.
- `b = 0.75`: Controls document length normalization.

After calculating the scores, chunks are sorted in descending order of relevance. The system returns the top-k chunks requested by the user.

The BM25 index is built during indexing and saved for subsequent retrieval operations.

## Performance analysis

The retrieval system was evaluated using **Recall@5** on two datasets:

| Dataset | Recall@5 |
|---|---:|
| Documentation | 87% |
| Code | 55% |

These results measure the system's ability to retrieve relevant chunks within the top 5 results.

# Design Decisions

Several technical decisions were made during development to keep the system efficient, understandable, and suitable for local execution.

- **BM25 for retrieval:** BM25 was chosen as the lexical retrieval algorithm because it considers term frequency, term importance, and document length when ranking relevant chunks.

- **Chunk-based processing:** Documents are divided into smaller chunks instead of being indexed as entire files. This allows the retriever to identify more specific and relevant information.

- **Chunk overlap:** A 20% overlap is used between consecutive chunks to reduce information loss when splitting documents and help preserve context across chunk boundaries.

- **Local language model:** Qwen3-0.6B was selected for answer generation to allow the system to run locally without depending on external language model APIs.

- **Python and Pydantic:** Python was used to implement the pipeline, while Pydantic provides structured data models and input validation to improve data consistency and reliability.

- **Persistent indexing:** The generated index and processed chunks are saved to disk so they can be reused without rebuilding the index every time the retrieval system runs.

# Challenges Faced

During development, several challenges were encountered:

- **Understanding BM25:** Implementing BM25 required understanding its mathematical components, particularly inverse document frequency (IDF), term frequency saturation, and document length normalization. This was addressed by studying technical articles and breaking down the formula into its individual components.

- **Retrieval performance:** Processing large collections of documents introduced performance challenges. The retrieval implementation was examined and optimized to reduce unnecessary computations when searching through indexed chunks.

- **Chunking strategy:** Finding an appropriate chunk size while preserving context was challenging. A fixed maximum chunk size combined with overlapping chunks was adopted to reduce information loss at chunk boundaries.

- **Data validation:** Ensuring that datasets followed the expected structure required handling missing fields, invalid UUIDs, malformed JSON files, and empty questions. Pydantic models and exception handling were used to validate incoming data.

- **Local language model integration:** Running a language model locally introduced challenges related to model loading, tokenization, and context-window limitations. These were addressed by using Hugging Face Transformers and checking input size before generation.

## Example usage

The following example demonstrates how to build the index, retrieve relevant chunks from a dataset, evaluate the retrieval results, and generate answers.

### 1. Build the index

Create the index using a chunk size of `2000`:

```bash
uv run python3 -m src index 2000
```

### 2. Search the dataset

Retrieve the top 5 relevant chunks for each question in the public dataset and save the results in the `output` directory:

```bash
uv run python3 -m src search_dataset \
    /home/akoudri/Projects/rag/datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
    5 \
    output
```

### 3. Evaluate the search results

Evaluate the retrieved results against the public dataset:

```bash
uv run python3 -m src evaluate \
    /home/akoudri/Projects/rag/output/dataset_docs_search.json \
    /home/akoudri/Projects/rag/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
```

### 4. Generate answers

Generate answers using the previously retrieved search results and save them in the `output` directory:

```bash
uv run python3 -m src answer_dataset \
    /home/akoudri/Projects/rag/output/datast_docs_search.json \
    output
```