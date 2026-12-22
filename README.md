# Tamil Nadu Farmer Schemes — Knowledge Graph RAG

A beginner-friendly Knowledge Graph Retrieval-Augmented Generation (RAG) application built with Python, LangChain, OpenAI, Neo4j AuraDB and Streamlit. The application retrieves scheme information from the Tamil Nadu Government portal, constructs a knowledge graph and answers questions using stored graph relationships and the original source documents. Users can interact with the application through a locally hosted Streamlit frontend or the original command-line interface.

## Project objective

Make government scheme details easier to access by extracting scheme names, departments, sponsors, beneficiaries, benefits, funding patterns, eligibility and application information. The project follows a simple, step-by-step Knowledge Graph RAG approach without vector databases, embeddings or agents.

**Data source:** [Tamil Nadu Government — Agriculture and Farmers Welfare scheme listing](https://www.tn.gov.in/scheme_list.php?dep_id=Mg==)

The portal listing returned 53 entries, including some MSME-related schemes. All 53 were retained as listed.

## Architecture

```mermaid
flowchart TD
    A[Government scheme listing and detail pages] --> B[Document Loader]
    B --> C[53 individual text documents]
    C --> D[Entity Extraction]
    D --> E[Relationship Mapping]
    E --> F[(Neo4j AuraDB)]
    U[User] --> S[Streamlit Frontend or CLI]
    S --> G[Cypher Graph Query]
    G --> F
    F --> H[Graph context and original source text]
    H --> I[GPT-4o-mini Answer Generation]
    I --> J[Answer with source URL]
    J --> S
```

- **Document loading:** Requests and BeautifulSoup collect individual scheme URLs; LangChain WebBaseLoader loads the pages.
- **Entity extraction:** Basic Python captures predictable structured fields; LLMGraphTransformer extracts descriptive information.
- **Relationship mapping:** Nodes and relationships are combined into GraphDocument objects.
- **Graph storage:** Neo4j AuraDB stores the graph and original source documents.
- **Graph query:** Cypher retrieves relevant scheme information.
- **Answer generation:** A LangChain prompt, GPT-4o-mini and StrOutputParser generate a source-grounded response.
- **Frontend:** Streamlit displays all available schemes from Neo4j, accepts a question, and shows the generated answer, source reference and retrieved relationships.

## Technology stack

| Component | Technology |
| --- | --- |
| Programming language | Python 3.12 (tested with 3.12.10) |
| Framework | LangChain |
| Web extraction | Requests, BeautifulSoup, WebBaseLoader |
| Local document loading | TextLoader |
| LLM | OpenAI GPT-4o-mini |
| Entity and relationship extraction | Python, LLMGraphTransformer |
| Graph database | Neo4j AuraDB |
| Query language | Cypher |
| Answer pipeline | ChatPromptTemplate, ChatOpenAI, StrOutputParser |
| Credential management | python-dotenv |
| User interface | Streamlit (local web application) and command-line interface |

## Project structure

```text
tn_farmer_kg/
├── venv312/                 # Local virtual environment (not committed)
├── scheme_documents/        # Generated source documents
│   ├── scheme_1.txt
│   ├── ...
│   └── scheme_53.txt
├── .env                     # Local credentials (not committed)
├── .gitignore
├── doc_loader.py
├── check_fields.py          # Structured field validation
├── entity_extract.py        # Sample graph extraction and mapping
├── test_neo4j.py            # Database connectivity test
├── graph_storage.py         # Process and store scheme graph documents
├── graph_query.py           # Retrieve graph context using Cypher
├── graph_answer.py          # Generate answers using retrieved information
├── streamlit_app.py         # Locally hosted web interface
├── streamlit_kg_rag.webp     # Optional screenshot for this README
├── requirements.txt
└── README.md
```

## Setup and installation

### 1. Create and activate a virtual environment

Open Windows Command Prompt in the project folder.

```cmd
py -3.12 -m venv venv312
venv312\Scripts\activate
python --version
```

### 2. Install dependencies

```cmd
python -m pip install -r requirements.txt
python -m pip check
```

If your requirements file was created before adding the frontend, install Streamlit separately:

```cmd
python -m pip install streamlit
```

To capture the exact installed package versions, including Streamlit, run the following in the working project's activated virtual environment:

```cmd
python -m pip freeze > requirements.txt
```

The original implementation ran successfully despite deprecation warnings for the LangChain Community and Experimental packages. Unpinned future package releases may require compatibility changes.

### 3. Configure credentials

Create a local .env file in the project root. Obtain Neo4j credentials from the [Neo4j Aura Console](https://console.neo4j.io/).

```env
OPENAI_API_KEY=your_openai_api_key
NEO4J_URI=neo4j+s://your_database_id.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
```

Never commit real API keys or database credentials. Ensure .gitignore contains at least:

```gitignore
.env
venv312/
__pycache__/
*.pyc
```

## Execution steps

### Step 1 — Extract and save the scheme documents

```cmd
python doc_loader.py
```

The script discovers individual scheme links and saves their webpage content as text files in scheme_documents/.

### Step 2 — Validate extraction and relationships on one scheme

```cmd
python check_fields.py
python entity_extract.py
```

The sample used in development was Distribution of Gypsum (scheme_8.txt). The structured field extractor preserves exact values such as funding and benefit type, while the LLM extracts additional entities and relationships.

### Step 3 — Verify Neo4j connectivity

```cmd
python test_neo4j.py
```

Expected message: Neo4j AuraDB connected successfully!

### Step 4 — Store the complete knowledge graph

In graph_storage.py, first use the sample configuration:

```python
scheme_numbers = [8]
```

```cmd
python graph_storage.py
```

After validating the sample, change the setting to process all 53 documents:

```python
scheme_numbers = range(1, 54)
```

Run graph_storage.py again. This step uses the OpenAI API for each document and may incur API charges. Scheme nodes use the original source URL as their unique identifier, with their human-readable scheme title stored in the name property.

### Step 5 — Retrieve graph information

```cmd
python graph_query.py
```

Enter a scheme name, for example Distribution of Gypsum. To visualize its relationships in the Aura query console, run:

```cypher
MATCH (s:Scheme)-[r]->(n)
WHERE s.name = "Distribution of Gypsum"
RETURN s, r, n
```

To count scheme records:

```cypher
MATCH (s:Scheme)
WHERE s.source_url STARTS WITH "https://www.tn.gov.in/scheme_details.php"
RETURN count(DISTINCT s.id) AS total
```

### Step 6 — Ask a question

```cmd
python graph_answer.py
```

Enter the scheme name and a question. The application queries Neo4j for related entities, retrieves the original source document, and sends both to GPT-4o-mini to generate an answer with source attribution.

### Step 7 — Launch the Streamlit frontend locally

Make sure the 53 scheme records have already been stored in Neo4j and the .env file is configured. You do not need to scrape the portal or rebuild the graph again to use the frontend.

```cmd
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

1. Select a scheme from the dropdown. The list is retrieved directly from Neo4j AuraDB.
2. Enter a question about the selected scheme.
3. Click **Get Answer**.
4. Review the generated answer and follow the official source link.
5. Expand **View retrieved graph relationships** to inspect the graph context.

The interface runs locally, while Neo4j AuraDB and the OpenAI API are accessed remotely. Press Ctrl+C in the terminal to stop the application.

### Frontend screenshot

![Tamil Nadu Scheme Assistant — verified local Streamlit run](streamlit_kg_rag.webp)

The screenshot from the completed implementation shows 53 available scheme records, the selected Distribution of Gypsum - Oil Seeds scheme, a beneficiary question, the generated answer, its official source link and the graph relationship viewer. To render the image on GitHub, place the captured streamlit_kg_rag.webp file alongside this README and commit it to the repository.

## Implementation results

| Check | Recorded result |
| --- | --- |
| Unique scheme links found | 53 |
| Scheme documents loaded | 53 |
| Document loading failures | 0 |
| Graph documents processed | 53 |
| Graph storage failures | 0 |
| Unique scheme records verified in Neo4j | 53 |
| Sample CLI answer generation runs | 2 successful executions |
| Streamlit local frontend | Successfully launched and tested |
| Scheme records displayed in frontend | 53 |

Example terminal outputs recorded during development:

```text
Enter scheme name: Production of foundation seeds
Enter your question: who are the beneficiaries?

The beneficiaries of the Production of Foundation Seeds scheme are farmers.

Source: https://www.tn.gov.in/scheme_details.php?id=MTQ1Mg==
```

```text
Enter scheme name: Training to Farmers
Enter your question: What benefits are provided?

The benefits provided under the "Training to Farmers" scheme include grants for farmers.

Source: https://www.tn.gov.in/scheme_details.php?id=MTU2Ng==
```

Example Streamlit test recorded during development:

```text
Selected scheme: Distribution of Gypsum - Oil Seeds
Question: who are the beneficiaries of this scheme

The beneficiaries of the Distribution of Gypsum - Oil Seeds scheme are farmers.

The interface displayed a link to the original government scheme page.
```

These are observed application outputs, not independent verification of eligibility or current scheme availability.

## Key learnings

- Web listings can be used to discover every individual document before extracting content.
- Structured fields can be extracted reliably using basic Python without using an LLM for every value.
- Knowledge graphs represent entities as nodes and connections as relationships.
- Neo4j stores relationships that can be queried through Cypher.
- Saving original source text helps an LLM answer questions when graph extraction omits details.
- Source URLs help users review the information used to generate an answer.
- Streamlit can expose the same existing graph retrieval and answer-generation logic through a beginner-friendly web interface.

## Current limitations

- The command-line interface requires an exact scheme name (capitalization ignored). The Streamlit interface lets the user choose a scheme from the available records. Cross-scheme questions are not yet supported.
- Some LLM-extracted entities and relationships have duplicates or classification errors. Repeated imports can retain alternative LLM-generated relationships.
- The portal listing includes some MSME schemes, and the project intentionally retains every listed entry.
- Successful extraction and storage do not establish that every field or generated answer is accurate. Check the original scheme page for current eligibility, benefits and availability.
- The source documents represent a point-in-time extraction and are not refreshed automatically.
- This is a learning project, not an official government advisory service.

## Possible future enhancements

- Improve relationship deduplication and extraction validation.
- Support partial scheme-name matching and cross-scheme questions.
- Improve the Streamlit experience with question suggestions and conversation history.
- Schedule periodic source updates and validate answer accuracy.

## Acknowledgements

Built as a hands-on Knowledge Graph RAG learning exercise using publicly available scheme information from the Government of Tamil Nadu.
