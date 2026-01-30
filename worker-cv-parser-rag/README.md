# CV Parse Project



This project is an advanced CV (resume) parsing pipeline that uses RAG (Retrieval-Augmented Generation) and LLMs (Large Language Models) to extract structured information from CVs in various formats (PDF, DOCX, images, etc.).

## Features
- **Multi-format CV parsing:** Supports PDF, DOCX, image files, and more.
- **Text extraction:** Uses `textract` and `LlamaParse` for robust text extraction.
- **Chunking and Embeddings:** Splits CV text into chunks and generates embeddings (BERT, LaBSE, etc.) for semantic search.
- **RAG-based querying:** For each CV section (basics, education, work experience, skills, certifications, languages, hobbies, awards, references, projects), the most relevant text chunks are retrieved and sent to the LLM with a section-specific query and output schema.
- **Schema enforcement:** Each LLM query includes a JSON schema, ensuring outputs match the expected structure for downstream validation and processing.
- **Fill rate calculation:** Computes the percentage of filled fields in the parsed CV, excluding certain fields and subfields as configured.

## How It Works
1. **Text Extraction:**
   - The CV file is processed using `textract`. If extraction fails, it falls back to `LlamaParse`.
2. **Chunking:**
   - The extracted text is split into semantic chunks using a custom splitter.
3. **Embeddings:**
   - Each chunk is embedded using a selected model (BERT).
4. **RAG Querying:**
   - For each CV section, a query is generated (with language detection) and embedded.
   - The most relevant chunks are selected using cosine similarity.
   - The query and context are sent to the LLM (OpenAI GPT-4o-mini) with a section-specific schema.
   - The LLM returns structured JSON for each section.
5. **Aggregation:**
   - All section results are aggregated into a single structured output (`final_result`).
6. **Fill Rate Calculation:**
   - The fill rate is calculated as the ratio of filled fields to total fields, excluding specified fields and subfields.
7. **Output:**
   - The final structured JSON, fill rate, and runtime are printed.

## Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   - Add your OpenAI API key and (optionally) LlamaParse API key to a `.env` file:
     ```
     OPENAI_API_KEY=your_openai_key
     LLMA_CLOUD_API_KEY=your_llamaparse_key
     ```

3. **Run the main script:**
   ```bash
   python src/main.py
   ```

4. **Change the CV file path:**
   - Edit the `cv_file_path` variable in `src/main.py` to point to your CV file.

## Output Example
- The script prints:
  - The parsed and structured CV as JSON
  - The fill rate (percentage of filled fields)
  - The time taken for processing

## Project Structure
- `src/main.py`: Main pipeline script
- `src/gpt_integration/gpt_query.py`: LLM query logic and schema definitions
- `src/embeddings/`: Embedding models
- `src/parsers/`: File parsers and text splitters
- `src/data/`: Example CV files

## Customization
- You can add or modify section queries and schemas in `gpt_query.py`.
- Change embedding models in `main.py`.
- Adjust excluded fields for fill rate calculation in `main.py`.

## License
MIT
