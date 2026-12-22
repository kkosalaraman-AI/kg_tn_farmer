# Tamil Nadu Farmer Schemes — Knowledge Graph RAG

A beginner-friendly Knowledge Graph Retrieval-Augmented Generation (RAG) application built with Python, LangChain, OpenAI and Neo4j AuraDB. The application retrieves scheme information from the Tamil Nadu Government portal, constructs a knowledge graph and answers questions using stored graph relationships and the original source documents.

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
    F --> G[Cypher Graph Query]
    G --> H[Graph context and original source text]
    H --> I[GPT-4o-mini Answer Generation]
    I --> J[Answer with source URL]
```

- **Document loading:** Requests and BeautifulSoup collect individual scheme URLs; LangChain WebBaseLoader loads the pages.
- **Entity extraction:** Basic Python captures predictable structured fields; LLMGraphTransformer extracts descriptive information.
- **Relationship mapping:** Nodes and relationships are combined into GraphDocument objects.
- **Graph storage:** Neo4j AuraDB stores the graph and original source documents.
- **Graph query:** Cypher retrieves relevant scheme information.
- **Answer generation:** A LangChain prompt, GPT-4o-mini and StrOutputParser generate a source-grounded response.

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
| User interface | Command-line interface |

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

The included requirements file lists the direct project dependencies. Exact versions from the original Windows environment were not recorded here. To reproduce that environment, run the following in the original activated virtual environment and use the resulting pinned file instead:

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

## Implementation results

| Check | Recorded result |
| --- | --- |
| Unique scheme links found | 53 |
| Scheme documents loaded | 53 |
| Document loading failures | 0 |
| Graph documents processed | 53 |
| Graph storage failures | 0 |
| Unique scheme records verified in Neo4j | 53 |
| Sample answer generation runs | 2 successful executions |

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

These are observed application outputs, not independent verification of eligibility or current scheme availability.

## Key learnings

- Web listings can be used to discover every individual document before extracting content.
- Structured fields can be extracted reliably using basic Python without using an LLM for every value.
- Knowledge graphs represent entities as nodes and connections as relationships.
- Neo4j stores relationships that can be queried through Cypher.
- Saving original source text helps an LLM answer questions when graph extraction omits details.
- Source URLs help users review the information used to generate an answer.

## Current limitations

- The user must enter the exact scheme name, with capitalization ignored, before asking a question.
- Some LLM-extracted entities and relationships have duplicates or classification errors. Repeated imports can retain alternative LLM-generated relationships.
- The portal listing includes some MSME schemes, and the project intentionally retains every listed entry.
- Successful extraction and storage do not establish that every field or generated answer is accurate. Check the original scheme page for current eligibility, benefits and availability.
- The source documents represent a point-in-time extraction and are not refreshed automatically.
- This is a learning project, not an official government advisory service.

## Possible future enhancements

- Improve relationship deduplication and extraction validation.
- Support partial scheme-name matching and cross-scheme questions.
- Add a simple user interface with Streamlit.
- Schedule periodic source updates and validate answer accuracy.

## Acknowledgements

Built as a hands-on Knowledge Graph RAG learning exercise using publicly available scheme information from the Government of Tamil Nadu.
