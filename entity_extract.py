from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_community.graphs.graph_document import (
    Node,
    Relationship,
    GraphDocument
)

# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Load the scheme document
loader = TextLoader(
    "scheme_documents/scheme_8.txt",
    encoding="utf-8"
)

documents = loader.load()
document = documents[0]

lines = document.page_content.splitlines()

# STEP 3: Extract structured fields using Python
def extract_field(field_name):

    for index, line in enumerate(lines):

        if line.strip() == field_name:

            if index + 1 < len(lines):

                value = lines[index + 1].strip()

                if value and not value.endswith(":"):
                    return value

    return "Not specified"


scheme_name = extract_field("Scheme Title/Name:")

department = extract_field("Concerned Department:")
sponsor = extract_field("Sponsered By:")
funding = extract_field("Funding Pattern:")
beneficiaries = extract_field("Beneficiaries:")
benefit = extract_field("Types of Benefits:")

source_url = lines[0].replace("Source URL: ", "").strip()

# STEP 4: Create the main scheme node
scheme_node = Node(
    id=scheme_name,
    type="Scheme",
    properties={"source_url": source_url}
)

nodes = [scheme_node]
relationships = []

# STEP 5: Map structured fields to relationships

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

# STEP 6: Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# STEP 7: Extract additional descriptive information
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
    Extract only information about the actual scheme.
    Ignore website menus, headers and footers.
    Use the scheme as the source node.
    Extract eligibility, crops and application details.
    Include contact officers mentioned in the document.
    Do not invent missing information.
    """
)

llm_graph_documents = transformer.convert_to_graph_documents(
    documents
)

# STEP 8: Combine Python and LLM relationships

for graph in llm_graph_documents:

    for relation in graph.relationships:

        if relation.source.type.lower() == "scheme":

            if relation.target not in nodes:
                nodes.append(relation.target)

            relationships.append(
                Relationship(
                    source=scheme_node,
                    target=relation.target,
                    type=relation.type
                )
            )

# STEP 9: Create the combined GraphDocument
graph_document = GraphDocument(
    nodes=nodes,
    relationships=relationships,
    source=document
)

# STEP 10: Display all entities
print("\n--- EXTRACTED ENTITIES ---\n")

for node in graph_document.nodes:

    print(f"Entity: {node.id}")
    print(f"Type: {node.type}")
    print("-" * 40)

# STEP 11: Display all relationships
print("\n--- EXTRACTED RELATIONSHIPS ---\n")

for relation in graph_document.relationships:

    print(
        f"{relation.source.id} "
        f"--[{relation.type}]--> "
        f"{relation.target.id}"
    )

print("\nTotal entities:", len(graph_document.nodes))
print("Total relationships:", len(graph_document.relationships))