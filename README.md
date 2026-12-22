# DocSensei — Enterprise Multi-Document Adaptive RAG Assistant

DocSensei is an enterprise-oriented, multi-document Retrieval-Augmented Generation (RAG) assistant that answers questions strictly from user-uploaded documents with page-level and file-level citations.

It combines dense and sparse hybrid retrieval, adaptive query routing, cross-encoder reranking, contextual compression, and conversation memory to provide accurate, context-aware, document-grounded responses.

## Features

- **Multi-format Document Ingestion** — Supports PDF, DOCX, PPTX, and TXT files in a single session.
- **Grounded Answers** — Generates responses strictly from uploaded documents and provides an explicit fallback when information is unavailable.
- **Adaptive RAG Decision Layer** — Classifies incoming queries and dynamically adjusts retrieval depth.
- **Hybrid Retrieval** — Combines dense vector search using Pinecone with sparse keyword retrieval using BM25.
- **Cross-Encoder Reranking** — Reorders retrieved candidates based on query relevance.
- **Contextual Compression** — Extracts only query-relevant information from retrieved chunks.
- **Conversation Memory** — Maintains recent conversation history for context-aware follow-up questions.
- **Query Rewriting** — Converts context-dependent follow-up questions into standalone queries.
- **Document Summarization** — Automatically generates structured summaries for uploaded documents.
- **Suggested Questions** — Generates questions at different difficulty levels based on document content.
- **OCR Fallback** — Extracts text from scanned PDF pages when native text extraction is insufficient.
- **Session Management** — Supports resetting document vectors, chunks, memory, summaries, and cached information.
- **RAG Evaluation Framework** — Evaluates retrieval quality, context relevance, answer faithfulness, and overall answer quality.

## Architecture

```text
                Uploaded Documents
             (PDF / DOCX / PPTX / TXT)
                        |
                        v
                Document Loaders
                        |
                        v
                  OCR Fallback
                        |
                        v
                   Text Cleaner
                        |
                        v
              Structure-Aware Chunker
                        |
                        v
                  Text Embeddings
                        |
             +----------+----------+
             |                     |
             v                     v
       Dense Retrieval        Sparse Retrieval
          Pinecone                  BM25
             |                     |
             +----------+----------+
                        |
                        v
                 Hybrid Retriever
                        |
                        v
                  Adaptive Router
                        |
                        v
                  Query Rewriter
                        |
                        v
                Cross-Encoder Reranker
                        |
                        v
                Contextual Compression
                        |
                        v
                   Answer Generator
                        |
                        v
                 Answer + Citations
                        |
                        v
                Conversation Memory
```

## System Components

### 1. Document Loaders

Supports multiple document formats:

- PDF using PyPDF.
- DOCX using Python-DOCX.
- PPTX using Python-PPTX.
- TXT using native text processing.

Extracts document content while preserving page-level and structural information wherever available.

### 2. OCR Fallback

Uses Tesseract OCR and Poppler to extract text from scanned PDF pages.

- Checks extracted text length.
- Triggers OCR when text extraction is insufficient.
- Processes pages at the configured OCR resolution.
- Integrates extracted text into the document ingestion pipeline.

### 3. Text Cleaner

The `clean_text()` function:

- Normalizes Unicode characters.
- Standardizes line endings.
- Removes redundant whitespace.
- Eliminates unnecessary blank lines.
- Preserves headings, bullets, and structural markers.

### 4. Structure-Aware Chunker

Uses a custom chunking implementation.

- Keeps headings attached to their corresponding content.
- Groups consecutive bullet points.
- Splits large text blocks recursively.
- Uses configurable chunk size and overlap.

Configuration:

| Parameter | Value |
|---|---:|
| Chunk Size | 1000 |
| Chunk Overlap | 150 |

### 5. Embedding Model

Uses Sentence Transformers to convert document chunks into dense vector representations.

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

- Embedding Dimension: 384
- L2-normalized embeddings.
- Batch-based embedding generation.

### 6. Dense Retrieval — Pinecone

Uses Pinecone as the vector database.

- Stores document chunk embeddings.
- Performs semantic similarity search.
- Retrieves contextually relevant document chunks.
- Supports deletion and re-indexing during new document ingestion.

### 7. Sparse Retrieval — BM25

Uses `BM25Okapi` from the `rank_bm25` library.

- Tokenizes document chunks.
- Calculates keyword relevance scores.
- Retrieves chunks based on lexical similarity.
- Rebuilds the sparse index after document ingestion.

### 8. Hybrid Retrieval

Combines dense and sparse retrieval to improve retrieval coverage.

The system:

1. Retrieves candidates from Pinecone and BM25.
2. Normalizes retrieval scores.
3. Combines scores using weighted fusion.
4. Ranks candidates based on their combined relevance.

Hybrid scoring:

```python
hybrid_score = (
    0.6 * dense_score +
    0.4 * bm25_score
)
```

### 9. Adaptive Query Router

An LLM-based routing layer classifies incoming queries into seven categories:

- Simple
- Complex
- Comparison
- Summarization
- Reasoning
- Multi-document
- Follow-up

Each query category is assigned a different retrieval depth.

| Query Type | Top-K |
|---|---:|
| Simple | 3 |
| Complex | 8 |
| Comparison | 8 |
| Summarization | 10 |
| Reasoning | 8 |
| Multi-document | 10 |
| Follow-up | 5 |

If the LLM router fails, a heuristic classification mechanism provides a fallback.

### 10. Query Rewriter

Handles context-dependent follow-up questions.

- Checks whether a query requires rewriting.
- Uses conversation history when necessary.
- Converts follow-up questions into standalone queries.
- Preserves the original intent of the question.

### 11. Cross-Encoder Reranker

Uses:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The reranker evaluates candidate chunks against the query and reorders them based on relevance.

Configuration:

| Parameter | Value |
|---|---:|
| Candidate Pool | 15 |
| Reranked Top-N | 8 |

### 12. Contextual Compression

Reduces unnecessary information in retrieved context.

- Processes the top-ranked retrieved chunks.
- Extracts sentences relevant to the current query.
- Removes unrelated information where possible.
- Preserves the original chunks if compression fails.

This helps reduce irrelevant context passed to the answer generator.

### 13. Answer Generator

Uses a Groq-hosted LLM to generate document-grounded responses.

- Uses retrieved context to generate answers.
- Avoids relying on external knowledge.
- Provides an explicit fallback when the answer is unavailable.
- Attaches document citations separately.

### 14. Conversation Memory

Maintains recent user and assistant interactions.

- Stores conversation turns.
- Supports context-aware follow-up questions.
- Provides conversation history to the query rewriter.
- Clears stored history during session reset.

### 15. Document Summarization

Automatically generates structured document summaries.

The generated summary includes:

- Executive Summary
- Key Topics
- Important Facts
- Key Numbers
- Conclusion

### 16. Suggested Question Generator

Generates five document-based questions across different difficulty levels:

- Basic
- Intermediate
- Advanced
- Comparison
- Analytical

These questions help users explore uploaded documents more effectively.

## RAG Evaluation Framework

DocSensei includes an evaluation framework to assess retrieval performance and answer-generation quality.

A curated evaluation dataset contains questions, reference answers, and manually annotated relevant chunk IDs.

Four evaluation techniques are implemented.

### 1. Recall@K

Measures whether the relevant document chunks are retrieved within the top K results.

It evaluates the retrieval system's ability to find the information needed to answer a question.

### 2. Context Precision

Measures the relevance of retrieved chunks to the user's query.

An LLM-based judge evaluates whether each retrieved chunk contains information useful for answering the question.

### 3. Faithfulness

Evaluates whether the generated answer is supported by the retrieved document context.

An LLM judge assigns a score based on how well the generated response is grounded in the available context.

### 4. LLM-as-a-Judge

Evaluates generated answer quality using a stronger evaluation model.

The answer is assessed across four dimensions:

- Correctness
- Relevance
- Completeness
- Clarity

### Evaluation Workflow

```text
             Evaluation Dataset
                     |
                     v
              Adaptive Retrieval
                     |
           +---------+---------+
           |         |         |
           v         v         v
        Recall    Context   Retrieved
         @K      Precision  Context
                               |
                               v
                        Answer Generation
                               |
                       +-------+-------+
                       |               |
                       v               v
                  Faithfulness    LLM-as-a-Judge
                       |               |
                       +-------+-------+
                               |
                               v
                       Evaluation Results
```

The framework helps identify retrieval issues, irrelevant context, unsupported responses, and answer-quality problems.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Main LLM | Groq — `openai/gpt-oss-20b` |
| Evaluation LLM | Groq — `openai/gpt-oss-120b` |
| Dense Vector Database | Pinecone |
| Sparse Retrieval | BM25Okapi |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Reranker | Cross-Encoder |
| Reranker Model | ms-marco-MiniLM-L-6-v2 |
| Document Parsing | PyPDF, Python-DOCX, Python-PPTX |
| OCR | Tesseract, Poppler |
| Interface | Gradio |
| Configuration | Python-dotenv |

## Configuration

| Parameter | Configuration |
|---|---|
| Embedding Dimension | 384 |
| Chunk Size | 1000 |
| Chunk Overlap | 150 |
| Dense Retrieval Weight | 0.6 |
| BM25 Retrieval Weight | 0.4 |
| Reranker Candidate Pool | 15 |
| Reranker Top-N | 8 |
| Compression Top-N | 5 |
| Conversation Memory Window | 6 |
| OCR Fallback | Enabled |
| OCR Minimum Characters | 20 |
| OCR DPI | 200 |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Monish-Ram250/DocSensei.git
cd DocSensei
```

### 2. Install Dependencies

```bash
pip install sentence-transformers
pip install pinecone
pip install groq
pip install gradio
pip install python-dotenv
pip install pypdf
pip install python-docx
pip install python-pptx
pip install rank-bm25
pip install pytesseract
pip install pdf2image
pip install matplotlib
pip install numpy
```

Ensure that Tesseract and Poppler are installed and configured for OCR functionality.

### 3. Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

Keep API keys private. Never commit your `.env` file to GitHub.

### 4. Run the Application

Open the project notebook and execute the cells in sequence.

The system initializes the required models, indexes documents, and prepares the RAG pipeline.

## Usage

### Document Ingestion

Upload supported documents through the application.

The system processes the files, extracts text, creates chunks, generates embeddings, and builds the retrieval indexes.

### Ask Questions

Enter a question related to the uploaded documents.

The system:

1. Classifies the query.
2. Determines retrieval depth.
3. Retrieves relevant document chunks.
4. Combines dense and sparse results.
5. Reranks retrieved chunks.
6. Compresses the context.
7. Generates a grounded answer.
8. Provides source citations.

### Session Reset

The session reset functionality clears:

- Pinecone vectors.
- BM25 index.
- Document chunks.
- Conversation memory.
- Cached summaries.
- Suggested questions.

This allows a fresh document-ingestion session.

## Output Format

Each generated response contains:

- **Answer:** Document-grounded natural-language response.
- **Citations:** Source file and page references.

When the requested information is unavailable, the system returns:

> I could not find this information in the uploaded documents.

## Deployment Status

### Local Deployment

The complete DocSensei pipeline has been implemented and tested locally.

The implementation includes:

- Multi-format document ingestion.
- OCR fallback.
- Dense and sparse hybrid retrieval.
- Adaptive query routing.
- Query rewriting.
- Cross-encoder reranking.
- Contextual compression.
- Grounded answer generation.
- Page-level and file-level citations.
- Conversation memory.
- Evaluation framework.

### Cloud Deployment

A permanent public deployment is not currently maintained because of the storage and compute requirements of the complete system.

The application relies on embedding models, a cross-encoder reranker, OCR dependencies, and a live Pinecone index.

A suitable paid cloud or dedicated ML hosting environment would be needed for reliable permanent deployment.

## Future Improvements

- Expand the evaluation dataset with more document types and question categories.
- Improve retrieval precision through retrieval parameter tuning.
- Add larger-scale benchmark evaluation.
- Introduce automated regression testing for retrieval and generation.
- Add monitoring for retrieval and answer-generation performance.
- Explore scalable cloud deployment.
- Improve evaluation reliability through human-reviewed ground truth.

## Repository

**GitHub:** https://github.com/Monish-Ram250

## Demonstration Video

A demonstration of DocSensei is available here:

[Watch DocSensei Demo](https://drive.google.com/file/d/1wA-c39SlXVfuX589gD_dTzUxCsD7Fb6y/view?usp=drive_link)

---

**DocSensei — Intelligent Document Understanding Through Adaptive Retrieval-Augmented Generation.**
