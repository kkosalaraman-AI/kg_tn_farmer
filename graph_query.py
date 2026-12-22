import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Connect to Neo4j AuraDB
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    refresh_schema=False
)

# STEP 3: Get the scheme name from the user
scheme_name = input("Enter scheme name: ").strip()

# STEP 4: Define the Cypher query
query = """
MATCH (s:Scheme)-[r]->(n)
WHERE toLower(s.name) = toLower($scheme_name)
RETURN s.name AS scheme,
       type(r) AS relationship,
       n.id AS entity
"""

# STEP 5: Execute the query
results = graph.query(
    query,
    params={"scheme_name": scheme_name}
)

# STEP 6: Display retrieved graph information
print("\n--- RETRIEVED GRAPH CONTEXT ---\n")

if results:

    for row in results:

        print(
            f"{row['scheme']} "
            f"--[{row['relationship']}]--> "
            f"{row['entity']}"
        )

else:

    print("No matching scheme found.")