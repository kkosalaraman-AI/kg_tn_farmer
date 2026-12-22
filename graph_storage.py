import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph
from langchain_neo4j.graphs.graph_document import (
    Node,
    Relationship,
    GraphDocument
)

# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Connect to Neo4j AuraDB
neo4j_graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    refresh_schema=False
)

print("Connected to Neo4j AuraDB!")

# STEP 3: Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# STEP 4: Initialize Graph Transformer
transformer = LLMGraphTransformer(
    llm=llm,

    allowed_nodes=[
        "Scheme",
        "Officer",
        "Eligibility",
        "Crop",
        "District",
        "Application",
        "Description"
    ],

    allowed_relationships=[
        "CONTACT_OFFICER",
        "HAS_ELIGIBILITY",
        "SUPPORTS_CROP",
        "AVAILABLE_IN",
        "HOW_TO_APPLY",
        "HAS_DESCRIPTION"
    ],

    additional_instructions="""
    Extract only actual scheme information.
    Ignore website menus, headers and footers.
    Use the scheme as the source node.
    Extract eligibility, crops, officers and application details.
    Do not invent missing information.
    """
)

# STEP 5: Function to extract structured fields
def extract_field(lines, field_name):

    for index, line in enumerate(lines):

        if line.strip() == field_name:

            if index + 1 < len(lines):

                value = lines[index + 1].strip()

                if value and not value.endswith(":"):
                    return value

    return "Not specified"


# STEP 6: Process scheme documents
processed_urls = []
failed_schemes = []

# Process all schemes
scheme_numbers = range(1, 54)

for number in scheme_numbers:

    try:

        loader = TextLoader(
            f"scheme_documents/scheme_{number}.txt",
            encoding="utf-8"
        )

        document = loader.load()[0]
        lines = document.page_content.splitlines()

        # Extract structured fields
        scheme_name = extract_field(lines, "Scheme Title/Name:")
        department = extract_field(lines, "Concerned Department:")
        sponsor = extract_field(lines, "Sponsered By:")
        funding = extract_field(lines, "Funding Pattern:")
        beneficiaries = extract_field(lines, "Beneficiaries:")
        benefit = extract_field(lines, "Types of Benefits:")

        if sponsor == "Not specified":
            sponsor = extract_field(lines, "Sponsored By:")

        if scheme_name == "Not specified":
            raise ValueError("Scheme name missing")

        source_url = lines[0].replace("Source URL: ", "").strip()

        if not source_url.startswith("https://"):
            raise ValueError("Source URL missing")

        document.metadata["id"] = source_url
        document.metadata["source"] = source_url

        # Create the scheme node
        scheme_node = Node(
            id=source_url,
            type="Scheme",
            properties={
                "name": scheme_name,
                "source_url": source_url
            }
        )

        nodes = [scheme_node]
        relationships = []

        # Map structured fields
        fields = [
            (department, "Department", "MANAGED_BY"),
            (sponsor, "Sponsor", "SPONSORED_BY"),
            (funding, "Funding", "HAS_FUNDING"),
            (beneficiaries, "Beneficiary", "BENEFITS"),
            (benefit, "Benefit", "PROVIDES")
        ]

        for value, node_type, relation_type in fields:

            if value != "Not specified":

                target_node = Node(
                    id=value,
                    type=node_type
                )

                nodes.append(target_node)

                relationships.append(
                    Relationship(
                        source=scheme_node,
                        target=target_node,
                        type=relation_type
                    )
                )

        # Extract additional information using LLM
        llm_graphs = transformer.convert_to_graph_documents(
            [document]
        )

        for graph in llm_graphs:

            for relation in graph.relationships:

                if relation.source.type.lower() == "scheme":

                    target_node = Node(
                        id=relation.target.id,
                        type=relation.target.type
                    )

                    if target_node not in nodes:
                        nodes.append(target_node)

                    relationships.append(
                        Relationship(
                            source=scheme_node,
                            target=target_node,
                            type=relation.type
                        )
                    )

        # Create GraphDocument
        graph_document = GraphDocument(
            nodes=nodes,
            relationships=relationships,
            source=document
        )

        # STEP 7: Store graph in Neo4j AuraDB
        neo4j_graph.add_graph_documents(
            [graph_document],
            include_source=True
        )

        processed_urls.append(source_url)

        print(f"Scheme {number}: {scheme_name} - Stored successfully!")

    except Exception as error:

        failed_schemes.append(number)

        print(f"Scheme {number} failed: {error}")

# STEP 8: Validate stored schemes
result = neo4j_graph.query(
    """
    MATCH (s:Scheme)
    WHERE s.id IN $urls
    RETURN count(DISTINCT s.id) AS total
    """,
    params={"urls": processed_urls}
)

print("\n--- GRAPH STORAGE SUMMARY ---")

print("Successfully processed:", len(processed_urls))
print("Failed schemes:", len(failed_schemes))
print("Verified schemes in Neo4j:", result[0]["total"])

if failed_schemes:
    print("Failed scheme numbers:", failed_schemes)