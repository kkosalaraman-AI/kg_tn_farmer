import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Retrieve Neo4j credentials
uri = os.getenv("NEO4J_URI")
username = os.getenv("NEO4J_USERNAME")
password = os.getenv("NEO4J_PASSWORD")

# STEP 3: Initialize Neo4j connection
driver = GraphDatabase.driver(
    uri,
    auth=(username, password)
)

# STEP 4: Verify the connection
try:

    driver.verify_connectivity()

    print("Neo4j AuraDB connected successfully!")

except Exception as error:

    print("Connection failed:", error)

finally:

    driver.close()